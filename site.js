const copy = document.querySelector("#copy");
if (navigator.clipboard?.writeText) {
  copy.hidden = false;
  copy.addEventListener("click", async () => {
    const citation = document.querySelector("#bibtex");
    const status = document.querySelector("#copy-status");
    try {
      await navigator.clipboard.writeText(citation.textContent + "\n");
      status.textContent = "Copied.";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(citation);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = "Citation selected. Use your keyboard to copy.";
    }
  });
}
