import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";

export function imageCoordinates(event, canvas) {
  const bounds = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(canvas.width - 1, Math.round((event.clientX - bounds.left) * canvas.width / bounds.width))),
    y: Math.max(0, Math.min(canvas.height - 1, Math.round((event.clientY - bounds.top) * canvas.height / bounds.height))),
  };
}

const FurnitureMaskCanvas = forwardRef(function FurnitureMaskCanvas({ image, mask, points, tool, brushSize, disabled, onPoint, onMaskChange }, ref) {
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

      const stroke = Math.max(2, Math.round(w / 320));
      const stripePeriod = Math.max(10, Math.round(w / 64));
      for (let y = 0; y < h; y += 1) {
        for (let x = 0; x < w; x += 1) {
          const idx = y * w + x;
          const out = idx * 4;
          if (!selected[idx]) {
            src[out + 3] = 0;
            continue;
          }
          // Check distance to mask boundary for crisp dual-contrast outline
          let isOuterEdge = false;
          let isInnerEdge = false;
          for (let d = 1; d <= stroke; d += 1) {
            if (
              x - d < 0 || x + d >= w || y - d < 0 || y + d >= h ||
              !selected[idx - d] || !selected[idx + d] ||
              !selected[idx - d * w] || !selected[idx + d * w]
            ) {
              isOuterEdge = true;
              break;
            }
          }
          if (!isOuterEdge) {
            const d2 = stroke * 2;
            if (
              x - d2 < 0 || x + d2 >= w || y - d2 < 0 || y + d2 >= h ||
              !selected[idx - d2] || !selected[idx + d2] ||
              !selected[idx - d2 * w] || !selected[idx + d2 * w]
            ) {
              isInnerEdge = true;
            }
          }

          if (isOuterEdge) {
            // Dark outer contour (visible on bright/white/green walls)
            src[out] = 17;
            src[out + 1] = 24;
            src[out + 2] = 39;
            src[out + 3] = 230;
          } else if (isInnerEdge) {
            // Bright crisp white inner contour (visible on dark/black/green surfaces)
            src[out] = 255;
            src[out + 1] = 255;
            src[out + 2] = 255;
            src[out + 3] = 235;
          } else {
            // Translucent electric indigo fill + subtle diagonal hatch (never blends with green/wood/white)
            const onStripe = ((x + y) % stripePeriod) < Math.max(2, Math.floor(stripePeriod / 6));
            if (onStripe) {
              src[out] = 255;
              src[out + 1] = 255;
              src[out + 2] = 255;
              src[out + 3] = 75;
            } else {
              src[out] = 99;
              src[out + 1] = 102;
              src[out + 2] = 241;
              src[out + 3] = 82;
            }
          }
        }
      }
      overlay.putImageData(pixels, 0, 0);
      context.drawImage(tinted, 0, 0);
    }
    points.forEach(point => {
      const r = Math.max(5, canvas.width / 130);
      context.beginPath();
      context.arc(point.x, point.y, r + 2, 0, Math.PI * 2);
      context.fillStyle = "rgba(17, 24, 39, 0.85)";
      context.fill();
      context.beginPath();
      context.arc(point.x, point.y, r, 0, Math.PI * 2);
      context.fillStyle = point.label ? "#6366f1" : "#dc2626";
      context.fill();
      context.strokeStyle = "#ffffff";
      context.lineWidth = 2;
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

  useEffect(redraw, [points]);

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