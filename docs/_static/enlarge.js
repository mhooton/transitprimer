// Click a figure, or press Enter on it, to see it at full size on the same
// page. Figures drawn by matplotlib are already links to their large version,
// so without this script they still open.
document.addEventListener("DOMContentLoaded", () => {
  const dialog = document.createElement("dialog");
  dialog.className = "enlarged";
  const large = document.createElement("img");
  dialog.append(large);
  dialog.addEventListener("click", () => dialog.close());
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && dialog.open) dialog.close();
  });
  document.body.append(dialog);

  const enlarge = (event, source, description) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return; // new tab
    event.preventDefault();
    large.src = source;
    large.alt = description;
    dialog.showModal();
  };

  const figures = document.querySelectorAll(
    ".bd-article img:not(.sd-card-img-top)");
  for (const image of figures) {
    if (image.closest(".animation, .colab-button, .sd-card")) continue;
    const link = image.closest("a");
    if (link) {
      if (!/\.(png|svg|jpe?g)$/i.test(link.pathname)) continue;
      link.addEventListener("click", (e) => enlarge(e, link.href, image.alt));
    } else {
      image.tabIndex = 0;
      image.setAttribute("role", "button");
      const open = (e) => enlarge(e, image.src, image.alt);
      image.addEventListener("click", open);
      image.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") open(e);
      });
    }
    image.classList.add("enlarges");
  }
});
