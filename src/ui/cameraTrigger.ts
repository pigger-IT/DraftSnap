/**
 * Mobile-compatible (iOS/Android Capacitor WebView + Desktop) camera & gallery trigger.
 * IMPORTANT: Must be invoked synchronously inside a user click/tap handler so mobile WebViews allow opening the camera.
 */
export function triggerImageInput(
	mode: "camera" | "gallery",
	onFileSelected: (file: File) => void
): void {
	const input = document.createElement("input");
	input.type = "file";
	input.accept = "image/*";
	if (mode === "camera") {
		input.setAttribute("capture", "environment");
	}

	input.style.position = "fixed";
	input.style.left = "-9999px";
	input.style.top = "-9999px";
	input.style.opacity = "0";
	input.style.pointerEvents = "none";
	document.body.appendChild(input);

	let cleaned = false;
	const cleanup = () => {
		if (cleaned) return;
		cleaned = true;
		if (input.parentNode) {
			input.parentNode.removeChild(input);
		}
	};

	input.addEventListener(
		"change",
		() => {
			const file = input.files && input.files[0] ? input.files[0] : null;
			cleanup();
			if (file) {
				onFileSelected(file);
			}
		},
		{ once: true }
	);

	// Cleanup if user cancels camera/picker
	input.addEventListener("cancel", cleanup, { once: true });
	window.addEventListener(
		"focus",
		() => {
			window.setTimeout(cleanup, 1500);
		},
		{ once: true }
	);

	input.click();
}
