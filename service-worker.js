const CACHE_NAME = "ccmaker-v34_1_8_embedded_background";

const APP_FILES = [
  "./",
  "./index.html",
  "./guide.html",
  "./manifest.json",
  "./css/style.css",
  "./css/panel.css",
  "./css/card.css",
  "./js/script.js",
  "./js/responsive.js",
  "./js/mobile-ui.js",
  "./js/template.js",
  "./js/ui.js",
  "./js/upload.js",
  "./js/onnx-cutout.js",
  "./js/background-drag.js",
  "./js/drag.js",
  "./js/stability.js",
  "./js/export.js",
  "./templates/templates.js",
  "./assets/backgrounds/bg1.jpg",
  "./assets/backgrounds/bg2.jpg",
  "./assets/backgrounds/bg3.jpg",
  "./assets/frames/frame1.png",
  "./assets/frames/frame2.png",
  "./assets/frames/frame3.png",
  "./assets/icons/icon-192.png",
  "./assets/icons/icon-512.png"
];

self.addEventListener("install", event => {
  event.waitUntil(caches.open(CACHE_NAME).then(cache => cache.addAll(APP_FILES)));
  self.skipWaiting();
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys().then(keys => Promise.all(keys.map(key => key !== CACHE_NAME ? caches.delete(key) : null)))
  );
  self.clients.claim();
});

self.addEventListener("fetch", event => {
  if (event.request.method !== "GET") return;
  const request = event.request;
  const url = new URL(request.url);

  // v34.1.8: 古いJS/CSSが残ると保存処理が旧版に戻るため、同一オリジンはネットワーク優先。
  if (url.origin === location.origin) {
    event.respondWith(
      fetch(request).then(response => {
        const copy = response.clone();
        if (response.ok) caches.open(CACHE_NAME).then(cache => cache.put(request, copy));
        return response;
      }).catch(() => caches.match(request).then(cached => cached || caches.match("./index.html")))
    );
    return;
  }

  event.respondWith(fetch(request).catch(() => caches.match(request)));
});
