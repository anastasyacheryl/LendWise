const EASE = 'cubic-bezier(.2, .7, .2, 1)';

/**
 * Use as a ref: the element slides up the first time it scrolls into view, and bars marked data-grow slide out.
 * Without the animation the content is simply visible, so nothing depends on it.
 */
export function slideIn(element) {
  if (!element || matchMedia('(prefers-reduced-motion: reduce)').matches) return undefined;
  const observer = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    observer.disconnect();
    element.animate(
      [{ opacity: 0, transform: 'translateY(36px)' }, { opacity: 1, transform: 'none' }],
      { duration: 700, easing: EASE },
    );
    element.querySelectorAll('[data-grow]').forEach((bar, index) => bar.animate(
      [{ transform: 'scaleX(0)' }, { transform: 'none' }],
      { duration: 800, delay: 200 + index * 90, easing: EASE, fill: 'backwards' },
    ));
  });
  observer.observe(element);
  return () => observer.disconnect();
}
