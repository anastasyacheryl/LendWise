import { useEffect, useRef, useState } from 'react';

const LINES = 46;
const PULSES = [4, 13, 21, 30, 38, 43];

// Even spacing looks mechanical, so each line is moved a little, the same way on every render.
const shift = (index) => Math.sin(index * 12.9898) * 0.5;

function path(index, from, { width, height }, target) {
  const place = (index + shift(index)) / (LINES - 1);
  if (from === 'left') {
    const y = (-0.3 + 1.25 * place) * height;
    const end = target * height + shift(index) * 6;
    return `M0 ${y} C${width * 0.5} ${y + shift(index + 7) * height * 0.35} ${width * 0.62} ${end} ${width} ${end}`;
  }
  const x = (-0.25 + 1.5 * place) * width;
  const end = target * width + shift(index) * 6;
  return `M${x} 0 C${x} ${height * 0.62} ${end} ${height * 0.5} ${end} ${height}`;
}

/** Decorative lines that run together into one point. `target` is that point, from 0 to 1 along the far edge.
 * Only the Home page lets light run along them (`moving`). */
export default function Strands({ from, target, moving = false }) {
  const ref = useRef(null);
  const [size, setSize] = useState(null);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize({ width, height });
    });
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);

  const end = from === 'left' ? { x2: size?.width, y2: 0 } : { x2: 0, y2: size?.height };
  return (
    <div className={`strands ${from}`} ref={ref} aria-hidden="true">
      {size && (
        <svg width={size.width} height={size.height} fill="none">
          <linearGradient id={`strand-${from}`} gradientUnits="userSpaceOnUse" x1="0" y1="0" {...end}>
            <stop offset="0" stopColor="#93c5fd" stopOpacity="0" />
            <stop offset=".42" stopColor="#93c5fd" stopOpacity=".16" />
            <stop offset=".75" stopColor="#60a5fa" stopOpacity=".6" />
            <stop offset="1" stopColor="#2563eb" stopOpacity=".95" />
          </linearGradient>
          {Array.from({ length: LINES }, (_, index) => (
            <path key={index} d={path(index, from, size, target)} stroke={`url(#strand-${from})`} strokeWidth={index % 5 ? 1 : 1.8} />
          ))}
          {moving && PULSES.map((index, order) => (
            <path key={index} className="pulse" pathLength="100" d={path(index, from, size, target)}
              style={{ animationDelay: `${order * -1.3}s` }} />
          ))}
        </svg>
      )}
    </div>
  );
}
