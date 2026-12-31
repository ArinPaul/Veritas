// Small line icons with a shared stroke and view box.
const paths = {
  arrow: "M4 12h16m-7-7 7 7-7 7",
  external: "M5 19 19 5M6 5h13v13",
  scan: "M3 8V4h5m8 0h5v4m0 8v4h-5m-8 0H3v-4m4-4 3 3 7-7",
  chart: "M4 20V10m7 10V4m7 16v-7",
  history: "M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v5l3 2",
  moon: "M21 13a9 9 0 1 1-10-10 8 8 0 0 0 10 10Z",
  sun: "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  books: "M3 4v16m4-16v16m4-16v16m4-15 5 15",
  shuffle: "M3 6h2c6 0 8 12 14 12h2m-3-3 3 3-3 3M3 18h2c2 0 3-1 5-3.5M14 9c2-2 3-3 5-3h2m-3-3 3 3-3 3",
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0m-10 4v-5m0-3v-.2",
  close: "m6 6 12 12M18 6 6 18",
  dna: "M3 3c0 14 18 4 18 18M3 21c0-14 18-4 18-18M6 5h12M6 19h12M9 8h6M9 16h6",
  heart: "M3 11C-1 5 7 0 12 6c5-6 13-1 9 5M3 13h5l2-4 3 7 2-4h6M5 16l7 6 7-6",
  brain: "M12 6a3 3 0 0 0-6 0q-4 1-3 6-2 4 2 6c1 5 7 4 7 0V6a3 3 0 0 1 6 0q4 1 3 6 2 4-2 6c-1 5-7 4-7 0M6 6q0 2 2 3m10-3q0 2-2 3M5 18q0-2 2-3m12 3q0-2-2-3m-5-5q0 3-3 3m3-3q0 3 3 3",
  flask: "M8 3h8m-6 0v7L3 20q0 1 2 1h14q2 0 2-1L14 10V3M7 15h10",
  github: "M12 .8a11.4 11.4 0 0 0-3.6 22.2c.6.1.8-.2.8-.5v-2.1c-3.2.7-3.9-1.4-3.9-1.4-.5-1.3-1.3-1.7-1.3-1.7-1-.7.1-.7.1-.7 1.2.1 1.8 1.2 1.8 1.2 1 1.8 2.7 1.3 3.4 1 .1-.7.4-1.2.7-1.5-2.6-.3-5.3-1.3-5.3-5.7 0-1.2.5-2.3 1.2-3.1-.1-.3-.5-1.5.1-3.1 0 0 1-.3 3.2 1.2a11 11 0 0 1 5.8 0c2.2-1.5 3.2-1.2 3.2-1.2.6 1.6.2 2.8.1 3.1.7.8 1.2 1.9 1.2 3.1 0 4.4-2.7 5.4-5.3 5.7.4.4.8 1.1.8 2.2v3c0 .3.2.6.8.5A11.4 11.4 0 0 0 12 .8Z"
};

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(svg.namespaceURI, "path");
  path.setAttribute("d", paths[name]);
  path.setAttribute("fill", name === "github" ? "currentColor" : "none");
  if (name !== "github") {
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.8");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
  }
  svg.append(path);
  return svg;
}

// A decorative point cloud, drawn at the actual pixel density of the screen.
export function terrain() {
  const canvas = document.querySelector("#terrain");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const scale = Math.min(3, window.devicePixelRatio || 1);
  canvas.width = w * scale;
  canvas.height = h * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale,scale);
  const dark = document.documentElement.classList.contains("dark");
  ctx.fillStyle = ctx.strokeStyle = dark ? "#8eabff" : "#3259f1";
  const fade = (x) => Math.max(0, Math.min(1,(x-.04)*3.2,(1-x)*5));
  const bump = (x) => Math.exp(-x*x);
  const wave = (x,z) => .62 + .31*z + .04*Math.sin(x*15+3*z)
    - .49*bump((x-.64-.17*z)/.156)*bump((z-.25)/.56)
    - .28*bump((x-.34+.1*z)/.135)*bump((z-.46)/.55)
    - .24*bump((x-.92+.3*z)/.19)*bump((z-.84)/.37);
  const point = (x,y,r) => {
    ctx.beginPath();
    ctx.arc(x,y,r,0,2*Math.PI);
    ctx.fill();
  };
  for (let x = w*.16; x < w; x+=36) {
    for (let y = 28; y<h; y+=36) {
      ctx.globalAlpha=.22*fade(x/w);
      ctx.fillRect(x,y,1.25,1.25);
    }
  }
  for (let j=0; j<49; j++) {
    const z=j/48;
    for (let i=0; i<w/4.5; i++) {
      const x=(i*4.5+z*24)/w, y=wave(x,z);
      ctx.globalAlpha=fade(x)*(.76-.46*z)*Math.min(1,(1-y)*6);
      point(x*w,y*h,.76+.33*z);
    }
  }
  for (const [x,z] of [[.345,.35],[.53,.72],[.677,.24],[.844,.48]]) {
    const y = wave(x,z)*h;
    ctx.globalAlpha=.42;
    ctx.setLineDash([2,4]);
    ctx.beginPath();ctx.moveTo(x*w, y);ctx.lineTo(x*w,h);ctx.stroke();
    ctx.globalAlpha=.11;
    point(x*w,y,10);
    ctx.globalAlpha=1;
    point(x*w,y,3.2);
  }
}
