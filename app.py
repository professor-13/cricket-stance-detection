import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os

st.title("🏏 Cricket Stance Detection")

uploaded_file = st.file_uploader("Upload a video", type=["mp4", "mov"])

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

if uploaded_file:
    st.video(uploaded_file)

    # Save uploaded file to a temp location
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    tfile.close()

    cap = cv2.VideoCapture(tfile.name)

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Create VideoWriter for output
    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    with mp_pose.Pose() as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )

            out.write(frame)

    cap.release()
    out.release()

    # Display processed video
    st.video(out_path)

    # Clean up temp files
    os.unlink(tfile.name)
    os.unlink(out_path)
