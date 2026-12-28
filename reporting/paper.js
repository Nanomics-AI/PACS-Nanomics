const viewer = document.querySelector("dialog");
const canvas = viewer.querySelector(".canvas");
const image = canvas.querySelector("img");
const title = viewer.querySelector("h3");
const zoomLabel = viewer.querySelector("output");
let scale = 1;

function zoom(value) {
  const x = (canvas.scrollLeft + canvas.clientWidth / 2) / canvas.scrollWidth;
  const y = (canvas.scrollTop + canvas.clientHeight / 2) / canvas.scrollHeight;
  scale = Math.max(1, Math.min(6, value));
  canvas.classList.toggle("zoom", scale > 1);
  image.style.width = scale * 100 + "%";
  zoomLabel.textContent = Math.round(scale * 100) + "%";
  canvas.scrollLeft = x * canvas.scrollWidth - canvas.clientWidth / 2;
  canvas.scrollTop = y * canvas.scrollHeight - canvas.clientHeight / 2;
}

document.querySelectorAll("article").forEach(article => {
  const preview = article.querySelector("img");
  article.querySelectorAll("button").forEach(button => {
    button.onclick = () => {
      title.textContent = image.alt = preview.alt;
      image.src = preview.src;
      viewer.showModal();
      document.body.style.overflow = "hidden";
      zoom(1);
    };
  });
});
viewer.querySelector(".close").onclick = () => viewer.close();
viewer.onclose = () => { document.body.style.overflow = ""; };
viewer.onclick = event => { if (event.target === viewer) viewer.close(); };
viewer.querySelector("[data-fit]").onclick = () => zoom(1);
viewer.querySelector("[data-less]").onclick = () => zoom(scale / 1.5);
viewer.querySelector("[data-more]").onclick = () => zoom(scale * 1.5);
image.ondblclick = () => zoom(scale > 1 ? 1 : 2);
viewer.onkeydown = event => {
  if (event.key === "+" || event.key === "=") zoom(scale * 1.5);
  if (event.key === "-") zoom(scale / 1.5);
  if (event.key === "0") zoom(1);
};

const links = [...document.querySelectorAll("nav a")];
const sections = links.map(link => document.getElementById(link.hash.slice(1)));
function updateNav() {
  let index = sections.findLastIndex(section => section.getBoundingClientRect().top <= 105);
  if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 2) index = links.length - 1;
  links.forEach((link, i) => link.classList.toggle("active", i === Math.max(0, index)));
}
window.addEventListener("scroll", updateNav, {passive: true});
updateNav();
const closed = [];
window.onbeforeprint = () => {
  document.querySelectorAll("details.data:not([open])").forEach(detail => {
    closed.push(detail);
    detail.open = true;
  });
};
window.onafterprint = () => closed.splice(0).forEach(detail => detail.open = false);
document.getElementById("print").onclick = () => window.print();
