import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io


st.set_page_config(
    page_title="Photo Editor",
    layout="wide"
)


st.title("📸 Photo Editor using OpenCV")


uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg","jpeg","png"]
)


def convert_image(img):

    buffer = io.BytesIO()

    Image.fromarray(img).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()



if uploaded_file:

    # Read Image
    image = Image.open(uploaded_file)

    image = np.array(image)


    original = image.copy()


    st.subheader("Original Image")

    st.image(
        original,
        use_container_width=True
    )


    st.sidebar.header("Controls")


    # Resize

    resize = st.sidebar.slider(
        "Resize %",
        10,
        200,
        100
    )


    width = int(image.shape[1] * resize/100)

    height = int(image.shape[0] * resize/100)


    image = cv2.resize(
        image,
        (width,height)
    )


    # Brightness

    brightness = st.sidebar.slider(
        "Brightness",
        -100,
        100,
        0
    )


    # Contrast

    contrast = st.sidebar.slider(
        "Contrast",
        1.0,
        3.0,
        1.0
    )


    image = cv2.convertScaleAbs(
        image,
        alpha=contrast,
        beta=brightness
    )



    # Grayscale

    if st.sidebar.button("Grayscale"):

        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )


    # Blur

    if st.sidebar.button("Blur"):

        image = cv2.GaussianBlur(
            image,
            (15,15),
            0
        )



    # Warm Filter

    if st.sidebar.button("Warm Filter"):

        image[:,:,0] = np.clip(
            image[:,:,0]+30,
            0,
            255
        )



    # Sharpen

    if st.sidebar.button("Sharpen"):

        kernel = np.array(
            [
                [0,-1,0],
                [-1,5,-1],
                [0,-1,0]
            ]
        )


        image = cv2.filter2D(
            image,
            -1,
            kernel
        )



    # Portrait Background Blur

    if st.sidebar.button(
        "Portrait Blur"
    ):

        blurred = cv2.GaussianBlur(
            image,
            (51,51),
            0
        )

        h,w = image.shape[:2]


        mask = np.zeros(
            (h,w),
            dtype=np.uint8
        )


        cv2.circle(
            mask,
            (w//2,h//2),
            min(h,w)//4,
            255,
            -1
        )


        image = np.where(
            mask[:,:,None]==255,
            image,
            blurred
        )



    # Extra Features


    if st.sidebar.button(
        "Edge Detection"
    ):

        image = cv2.Canny(
            image,
            100,
            200
        )



    if st.sidebar.button(
        "Sketch Effect"
    ):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        inv = 255-gray

        blur = cv2.GaussianBlur(
            inv,
            (21,21),
            0
        )

        image = cv2.divide(
            gray,
            255-blur,
            scale=256
        )



    if st.sidebar.button(
        "Cartoon Effect"
    ):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )


        edges = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            9,
            9
        )


        color = cv2.bilateralFilter(
            image,
            9,
            300,
            300
        )

        image = cv2.bitwise_and(
            color,
            color,
            mask=edges
        )



    st.subheader("Edited Image")


    st.image(
        image,
        use_container_width=True
    )



    st.download_button(
        "Download Image",
        data=convert_image(image),
        file_name="edited.png",
        mime="image/png"
    )