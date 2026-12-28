import { useRef, useState } from "react";
import { LuMoveHorizontal } from "react-icons/lu";

export default function BeforeAfterSlider({ beforeSrc, afterSrc, beforeLabel = "Original", afterLabel = "Replaced" }) {
  const [position, setPosition] = useState(50);
  const containerRef = useRef(null);
  const draggingRef = useRef(false);

  const updateFromClientX = (clientX) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPosition(Math.max(0, Math.min(100, pct)));
  };

  const onPointerDown = (event) => {
    draggingRef.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    updateFromClientX(event.clientX);
  };

  const onPointerMove = (event) => {
    if (!draggingRef.current) return;
    updateFromClientX(event.clientX);
  };

  const onPointerUp = () => {
    draggingRef.current = false;
  };

  const onKeyDown = (event) => {
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      setPosition((p) => Math.max(0, p - 5));
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      setPosition((p) => Math.min(100, p + 5));
    }
  };

  return (
    <div
      ref={containerRef}
      role="slider"
      tabIndex={0}
      aria-label="Compare original and replaced room"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(position)}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
      onKeyDown={onKeyDown}
      className="relative w-full select-none overflow-hidden touch-none cursor-ew-resize"
    >
      <img src={afterSrc} alt={afterLabel} className="block w-full h-auto pointer-events-none" draggable={false} />
      <div
        className="absolute inset-0 pointer-events-none"
        style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
      >
        <img src={beforeSrc} alt={beforeLabel} className="block w-full h-full object-cover" draggable={false} />
      </div>

      <span className="pointer-events-none absolute top-3 left-3 rounded-sm bg-black/65 px-2.5 py-1 text-xs font-medium text-white backdrop-blur-xs">
        {beforeLabel}
      </span>
      <span className="pointer-events-none absolute top-3 right-3 rounded-sm bg-black/65 px-2.5 py-1 text-xs font-medium text-white backdrop-blur-xs">
        {afterLabel}
      </span>

      <div
        className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow-[0_0_8px_rgba(0,0,0,0.65)]"
        style={{ left: `${position}%` }}
      >
        <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-9 h-9 rounded-full bg-white text-black shadow-md flex items-center justify-center border border-black/15">
          <LuMoveHorizontal size={18} />
        </div>
      </div>
    </div>
  );
}
