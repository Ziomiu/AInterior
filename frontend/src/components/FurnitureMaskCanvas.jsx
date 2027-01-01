import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";

export function imageCoordinates(event, canvas) {
  const bounds = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(canvas.width - 1, Math.round((event.clientX - bounds.left) * canvas.width / bounds.width))),
    y: Math.max(0, Math.min(canvas.height - 1, Math.round((event.clientY - bounds.top) * canvas.height / bounds.height))),
  };
}

const FurnitureMaskCanvas = forwardRef(function FurnitureMaskCanvas(
  { image, mask, points, detectedObjects = [], selectedObjectId = null, tool, brushSize, disabled, onPoint, onSelectDetected, onMaskChange },
  ref,
) {
  const canvasRef = useRef(null);
  const photoRef = useRef(null);
  const maskRef = useRef(null);
  const drawingRef = useRef(false);
  const previousRef = useRef(null);
  const undoRef = useRef([]);

  const redraw = () => {
    const canvas = canvasRef.current;
    const photo = photoRef.current;
    if (!canvas || !photo) return;
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(photo, 0, 0, canvas.width, canvas.height);
    if (maskRef.current) {
      const w = canvas.width;
      const h = canvas.height;
      const tinted = document.createElement("canvas");
      tinted.width = w;
      tinted.height = h;
      const overlay = tinted.getContext("2d");
      overlay.drawImage(maskRef.current, 0, 0, w, h);
      const pixels = overlay.getImageData(0, 0, w, h);
      const src = pixels.data;
      const selected = new Uint8Array(w * h);
      for (let i = 0, p = 0; i < src.length; i += 4, p += 1) {
        selected[p] = src[i] > 127 ? 1 : 0;
      }

      // Spotlight / Focus Mask style:
      // - Outside the mask: subtle dark cinema dim so the selected furniture pops on ANY room color
      // - Inside the mask: 100% crisp, true-color furniture pixels (no color tint covering the object)
      // - Silhouette contour: luminous white rim for universal contrast
      const rim = Math.max(2, Math.round(w / 380));
      for (let y = 0; y < h; y += 1) {
        for (let x = 0; x < w; x += 1) {
          const idx = y * w + x;
          const out = idx * 4;
          if (!selected[idx]) {
            src[out] = 15;
            src[out + 1] = 14;
            src[out + 2] = 13;
            src[out + 3] = 108;
            continue;
          }
          let isEdge = false;
          for (let d = 1; d <= rim; d += 1) {
            if (
              x - d < 0 || x + d >= w || y - d < 0 || y + d >= h ||
              !selected[idx - d] || !selected[idx + d] ||
              !selected[idx - d * w] || !selected[idx + d * w]
            ) {
              isEdge = true;
              break;
            }
          }
          if (isEdge) {
            src[out] = 255;
            src[out + 1] = 255;
            src[out + 2] = 255;
            src[out + 3] = 240;
          } else {
            src[out + 3] = 0;
          }
        }
      }
      overlay.putImageData(pixels, 0, 0);
      context.drawImage(tinted, 0, 0);
    } else if (detectedObjects.length > 0) {
      // Draw subtle interactive bounding boxes + labels for all auto-detected items
      const strokeW = Math.max(2, Math.round(canvas.width / 420));
      const fontSize = Math.max(12, Math.round(canvas.width / 60));
      context.font = `600 ${fontSize}px system-ui, sans-serif`;
      detectedObjects.forEach((obj, idx) => {
        if (!Array.isArray(obj.bbox) || obj.bbox.length !== 4) return;
        const [x1, y1, x2, y2] = obj.bbox;
        const isCurrent = obj.object_id === selectedObjectId;
        context.save();
        context.strokeStyle = isCurrent ? "#ffffff" : "rgba(255,255,255,0.85)";
        context.lineWidth = strokeW;
        context.setLineDash([strokeW * 3, strokeW * 2]);
        context.strokeRect(x1, y1, x2 - x1, y2 - y1);
        context.setLineDash([]);
        const label = `${idx + 1}. ${(obj.classification?.label || obj.detector_label || "item")}`;
        const padX = Math.max(6, Math.round(fontSize * 0.5));
        const padY = Math.max(3, Math.round(fontSize * 0.3));
        const textW = context.measureText(label).width;
        const pillH = fontSize + padY * 2;
        const pillY = Math.max(0, y1 - pillH - 2);
        context.fillStyle = "rgba(18, 22, 18, 0.78)";
        context.fillRect(x1, pillY, textW + padX * 2, pillH);
        context.fillStyle = "#ffffff";
        context.textBaseline = "top";
        context.fillText(label, x1 + padX, pillY + padY);
        context.restore();
      });
    }
    points.forEach(point => {
      const r = Math.max(5, canvas.width / 135);
      context.beginPath();
      context.arc(point.x, point.y, r, 0, Math.PI * 2);
      context.fillStyle = point.label ? "#788e6d" : "#dc2626";
      context.fill();
      context.strokeStyle = "#ffffff";
      context.lineWidth = 2.5;
      context.stroke();
    });
  };

  useEffect(() => {
    let active = true;
    undoRef.current = [];
    maskRef.current = null;
    const photo = new Image();
    photo.onload = () => {
      if (!active) return;
      photoRef.current = photo;
      canvasRef.current.width = photo.naturalWidth;
      canvasRef.current.height = photo.naturalHeight;
      redraw();
    };
    photo.src = image;
    return () => { active = false; };
  }, [image]);

  useEffect(() => {
    let active = true;
    if (!mask) {
      maskRef.current = null;
      redraw();
      return;
    }
    const source = new Image();
    source.onload = () => {
      if (!active) return;
      const next = document.createElement("canvas");
      next.width = source.naturalWidth;
      next.height = source.naturalHeight;
      next.getContext("2d").drawImage(source, 0, 0);
      maskRef.current = next;
      redraw();
    };
    source.src = mask;
    return () => { active = false; };
  }, [mask]);

  useEffect(redraw, [points, detectedObjects, selectedObjectId]);

  useImperativeHandle(ref, () => ({
    undo() {
      const previous = undoRef.current.pop();
      if (previous) onMaskChange(previous);
    },
  }));

  const paint = position => {
    const context = maskRef.current.getContext("2d");
    context.strokeStyle = tool === "erase" ? "black" : "white";
    context.fillStyle = context.strokeStyle;
    context.lineWidth = brushSize;
    context.lineCap = "round";
    context.beginPath();
    context.moveTo(previousRef.current.x, previousRef.current.y);
    context.lineTo(position.x, position.y);
    context.stroke();
    context.beginPath();
    context.arc(position.x, position.y, brushSize / 2, 0, Math.PI * 2);
    context.fill();
    previousRef.current = position;
    redraw();
  };

  const start = event => {
    if (disabled || !photoRef.current) return;
    const canvas = canvasRef.current;
    const position = imageCoordinates(event, canvas);
    if (tool === "select" && !maskRef.current && detectedObjects.length > 0 && onSelectDetected) {
      // If user clicks inside an auto-detected furniture box, select it immediately (zero GPU wait)
      const hits = detectedObjects.filter(obj => {
        if (!Array.isArray(obj.bbox) || obj.bbox.length !== 4) return false;
        const [x1, y1, x2, y2] = obj.bbox;
        return position.x >= x1 && position.x <= x2 && position.y >= y1 && position.y <= y2;
      });
      if (hits.length > 0) {
        // Pick smallest matching box when nested (e.g., lamp in front of sofa)
        hits.sort((a, b) => (a.area_ratio || 1) - (b.area_ratio || 1));
        onSelectDetected(hits[0]);
        return;
      }
    }
    if (tool === "select" || tool === "include" || tool === "exclude") {
      onPoint({ ...position, label: event.shiftKey || event.button === 2 || tool === "exclude" ? 0 : 1 });
      return;
    }
    if (!maskRef.current) return;
    undoRef.current.push(maskRef.current.toDataURL("image/png"));
    undoRef.current = undoRef.current.slice(-10);
    drawingRef.current = true;
    canvas.setPointerCapture(event.pointerId);
    previousRef.current = position;
    paint(position);
  };

  const stop = () => {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    onMaskChange(maskRef.current.toDataURL("image/png"));
  };

  return <canvas ref={canvasRef} aria-label="Furniture mask editor" className="block w-full h-auto touch-none cursor-crosshair"
    onContextMenu={event => event.preventDefault()} onPointerDown={start}
    onPointerMove={event => { if (drawingRef.current) paint(imageCoordinates(event, canvasRef.current)); }}
    onPointerUp={stop} onPointerCancel={stop} />;
});

export default FurnitureMaskCanvas;