function setupCamera(area) {
    const video = area.querySelector("[data-video]");
    const canvas = area.querySelector("[data-canvas]");
    const preview = area.querySelector("[data-preview]");
    const captureInput = area.querySelector("[data-capture-input]");
    const fileInput = area.querySelector("input[type='file']");
    const startButton = area.querySelector("[data-start]");
    const captureButton = area.querySelector("[data-capture]");
    const stopButton = area.querySelector("[data-stop]");
    let stream = null;

    async function startCamera() {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "user" },
            audio: false,
        });
        video.srcObject = stream;
        await video.play();
        video.style.display = "block";
        preview.style.display = "none";
    }

    function stopCamera() {
        if (!stream) {
            return;
        }

        stream.getTracks().forEach((track) => track.stop());
        stream = null;
        video.srcObject = null;
    }

    function capturePhoto() {
        if (!video.videoWidth || !video.videoHeight) {
            return;
        }

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext("2d").drawImage(video, 0, 0);

        const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
        captureInput.value = dataUrl;
        preview.src = dataUrl;
        preview.style.display = "block";
        fileInput.value = "";
        stopCamera();
    }

    fileInput.addEventListener("change", () => {
        captureInput.value = "";
        preview.style.display = "none";
    });

    startButton.addEventListener("click", async () => {
        try {
            await startCamera();
        } catch (error) {
            alert(`Camera unavailable: ${error.message}`);
        }
    });

    captureButton.addEventListener("click", capturePhoto);
    stopButton.addEventListener("click", stopCamera);
}

document.querySelectorAll("[data-camera]").forEach(setupCamera);
