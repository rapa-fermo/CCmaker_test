/* =========================
   v34.1: ONNX Runtime Web character cutout / cover only
   ========================= */
document.addEventListener("DOMContentLoaded", () => {
  const cutoutButton = document.getElementById("aiCutoutButton");
  const undoButton = document.getElementById("aiCutoutUndoButton");
  const statusEl = document.getElementById("aiCutoutStatus");
  const autoCropEl = document.getElementById("aiCutoutAutoCrop");
  const thresholdEl = document.getElementById("aiCutoutThreshold");

  if (!cutoutButton || !window.App) return;

  const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/ort.min.js";
  const ORT_WASM_PATH = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/";
  const DEFAULT_MODEL_URL = "https://huggingface.co/onnx-community/modnet-webnn/resolve/main/onnx/model.onnx";
  const MODEL_INPUT_SIZE = 512;

  let ortReadyPromise = null;
  let sessionPromise = null;
  let lastOriginalPhoto = "";

  function isCoverLayout() {
    const layout = window.App && App.state ? (App.state.layout || "portrait") : "portrait";
    return layout !== "magazine";
  }

  function updateCutoutVisibility() {
    const box = cutoutButton.closest(".cutout-options");
    const visible = isCoverLayout();
    if (box) box.hidden = !visible;
    if (!visible) {
      setStatus("AIキャラ切り抜きは表紙風（縦型）専用です。見開き風ではフレーム・背景演出を優先するため非表示にしています。");
    } else if (!statusEl.dataset.userMessage) {
      setStatus("表紙風（縦型）専用です。写真からキャラクター部分の切り抜きを試みます。");
    }
  }

  function setStatus(message, isError = false) {
    if (!statusEl) return;
    statusEl.textContent = message;
    statusEl.classList.toggle("is-error", !!isError);
    statusEl.dataset.userMessage = message ? "1" : "";
  }

  async function ensureOrt() {
    if (window.ort) return window.ort;
    if (ortReadyPromise) return ortReadyPromise;

    ortReadyPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = ORT_CDN;
      script.async = true;
      script.onload = () => {
        if (!window.ort) {
          reject(new Error("ONNX Runtime Webを読み込めませんでした。"));
          return;
        }
        window.ort.env.wasm.wasmPaths = ORT_WASM_PATH;
        // スマホの安定性を優先してWASM実行に寄せる。
        window.ort.env.wasm.numThreads = 1;
        resolve(window.ort);
      };
      script.onerror = () => reject(new Error("ONNX Runtime Webの読み込みに失敗しました。通信状態を確認してください。"));
      document.head.appendChild(script);
    });

    return ortReadyPromise;
  }

  async function getSession() {
    if (sessionPromise) return sessionPromise;

    sessionPromise = (async () => {
      const ort = await ensureOrt();
      return ort.InferenceSession.create(DEFAULT_MODEL_URL, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all"
      });
    })();

    return sessionPromise;
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("画像を読み込めませんでした。"));
      img.src = src;
    });
  }

  function makeInputTensor(img, ort) {
    const canvas = document.createElement("canvas");
    canvas.width = MODEL_INPUT_SIZE;
    canvas.height = MODEL_INPUT_SIZE;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    const area = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
    const data = new Float32Array(3 * area);

    for (let i = 0, p = 0; i < imageData.length; i += 4, p++) {
      // MODNet系の一般的な前処理: RGBを[-1, 1]へ正規化。
      data[p] = imageData[i] / 127.5 - 1;               // R
      data[p + area] = imageData[i + 1] / 127.5 - 1;    // G
      data[p + area * 2] = imageData[i + 2] / 127.5 - 1;// B
    }

    return new ort.Tensor("float32", data, [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]);
  }

  function extractOutputTensor(outputs) {
    const values = Object.values(outputs || {});
    if (!values.length) throw new Error("モデルの出力が取得できませんでした。");
    // もっとも要素数が多い出力をマスクとして使う。
    return values.slice().sort((a, b) => b.data.length - a.data.length)[0];
  }

  function normalizeMaskValue(value) {
    if (!Number.isFinite(value)) return 0;
    // モデルによって[-1,1]や[0,1]の可能性があるため吸収。
    if (value < 0) value = (value + 1) / 2;
    return Math.max(0, Math.min(1, value));
  }

  function buildMaskCanvas(maskTensor, targetW, targetH) {
    const dims = maskTensor.dims || [];
    const data = maskTensor.data;
    const maskW = dims[dims.length - 1] || MODEL_INPUT_SIZE;
    const maskH = dims[dims.length - 2] || MODEL_INPUT_SIZE;

    const small = document.createElement("canvas");
    small.width = maskW;
    small.height = maskH;
    const sctx = small.getContext("2d");
    const imgData = sctx.createImageData(maskW, maskH);

    for (let i = 0; i < maskW * maskH; i++) {
      const a = Math.round(normalizeMaskValue(data[i]) * 255);
      const j = i * 4;
      imgData.data[j] = a;
      imgData.data[j + 1] = a;
      imgData.data[j + 2] = a;
      imgData.data[j + 3] = 255;
    }
    sctx.putImageData(imgData, 0, 0);

    const large = document.createElement("canvas");
    large.width = targetW;
    large.height = targetH;
    const lctx = large.getContext("2d", { willReadFrequently: true });
    lctx.imageSmoothingEnabled = true;
    lctx.imageSmoothingQuality = "high";
    lctx.drawImage(small, 0, 0, targetW, targetH);
    return large;
  }

  function resizeDataUrlIfNeeded(dataUrl, maxLongSide = 1800) {
    return new Promise(resolve => {
      const image = new Image();
      image.onload = () => {
        const w = image.naturalWidth || image.width;
        const h = image.naturalHeight || image.height;
        const longSide = Math.max(w, h);
        if (!longSide || longSide <= maxLongSide) {
          resolve(dataUrl);
          return;
        }

        const ratio = maxLongSide / longSide;
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(w * ratio));
        canvas.height = Math.max(1, Math.round(h * ratio));
        const ctx = canvas.getContext("2d");
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL("image/png"));
      };
      image.onerror = () => resolve(dataUrl);
      image.src = dataUrl;
    });
  }

  function createTransparentCutout(img, maskCanvas, threshold, doCrop) {
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);

    const src = ctx.getImageData(0, 0, w, h);
    const mctx = maskCanvas.getContext("2d", { willReadFrequently: true });
    const mask = mctx.getImageData(0, 0, w, h).data;
    const out = src.data;
    const t = Math.max(0.01, Math.min(0.8, threshold / 100));

    let minX = w, minY = h, maxX = -1, maxY = -1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        let a = mask[i] / 255;
        // 低い値は透明、高い値は維持。中間はなめらかに補間。
        a = Math.max(0, Math.min(1, (a - t) / (1 - t)));
        out[i + 3] = Math.round(a * 255);
        if (a > 0.08) {
          if (x < minX) minX = x;
          if (y < minY) minY = y;
          if (x > maxX) maxX = x;
          if (y > maxY) maxY = y;
        }
      }
    }
    ctx.putImageData(src, 0, 0);

    if (!doCrop || maxX < minX || maxY < minY) {
      return canvas.toDataURL("image/png");
    }

    const pad = Math.round(Math.max(w, h) * 0.04);
    minX = Math.max(0, minX - pad);
    minY = Math.max(0, minY - pad);
    maxX = Math.min(w - 1, maxX + pad);
    maxY = Math.min(h - 1, maxY + pad);

    const cropW = maxX - minX + 1;
    const cropH = maxY - minY + 1;
    const cropped = document.createElement("canvas");
    cropped.width = cropW;
    cropped.height = cropH;
    cropped.getContext("2d").drawImage(canvas, minX, minY, cropW, cropH, 0, 0, cropW, cropH);
    return cropped.toDataURL("image/png");
  }

  async function runCutout() {
    if (!isCoverLayout()) {
      alert("AIキャラ切り抜きは表紙風（縦型）専用です。カードタイプを表紙風に切り替えてから使用してください。");
      updateCutoutVisibility();
      return;
    }

    if (!App.state.photo) {
      alert("先に写真をアップロードしてください。");
      return;
    }

    cutoutButton.disabled = true;
    setStatus("ONNXモデルを読み込み中です。初回は少し時間がかかります…");

    try {
      const img = await loadImage(App.state.photo);
      const ort = await ensureOrt();
      const session = await getSession();
      setStatus("キャラクター領域を推定中です…");

      const inputName = session.inputNames[0];
      const feeds = {};
      feeds[inputName] = makeInputTensor(img, ort);
      const outputs = await session.run(feeds);
      const mask = extractOutputTensor(outputs);

      setStatus("透明PNGを生成中です…");
      const maskCanvas = buildMaskCanvas(mask, img.naturalWidth || img.width, img.naturalHeight || img.height);
      const threshold = Number(thresholdEl?.value || 18);
      const rawDataUrl = createTransparentCutout(img, maskCanvas, threshold, autoCropEl?.checked !== false);
      const dataUrl = await resizeDataUrlIfNeeded(rawDataUrl, 1200);

      lastOriginalPhoto = App.state.photo;
      App.state.photo = dataUrl;
      App.state.photoCutout = true;
      App.state.photoTransform = { x: 0, y: 0, scale: 1 };
      App.render();
      App.saveLocal();

      if (undoButton) undoButton.hidden = false;
      setStatus("切り抜き完了。仕上がりが合わない場合は『元の写真に戻す』または境界の強さを調整してください。｣");
    } catch (err) {
      console.error(err);
      setStatus(err.message || "切り抜きに失敗しました。", true);
      alert("AI切り抜きに失敗しました。通信環境、ブラウザ対応、画像サイズを確認してください。\n\n" + (err.message || ""));
    } finally {
      cutoutButton.disabled = false;
    }
  }

  cutoutButton.addEventListener("click", runCutout);
  updateCutoutVisibility();
  document.getElementById("cardTypeSelect")?.addEventListener("change", () => setTimeout(updateCutoutVisibility, 0));
  document.getElementById("templateSelect")?.addEventListener("change", () => setTimeout(updateCutoutVisibility, 0));
  window.addEventListener("resize", updateCutoutVisibility);

  undoButton?.addEventListener("click", () => {
    if (!lastOriginalPhoto) return;
    App.state.photo = lastOriginalPhoto;
    App.state.photoCutout = false;
    App.state.photoTransform = { x: 0, y: 0, scale: 1 };
    App.render();
    App.saveLocal();
    undoButton.hidden = true;
    setStatus("元の写真に戻しました。境界の強さを変えて再実行できます。｣");
  });
});
