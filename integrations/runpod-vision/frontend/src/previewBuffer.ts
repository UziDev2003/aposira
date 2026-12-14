// Smooth short network bursts without building a backlog behind a live camera.
export class PreviewBuffer {
  private queue: { image: Blob; arrived: number }[] = [];
  private timer?: ReturnType<typeof setTimeout>;
  private previous = -1;
  private interval = 50;
  private show: (image: Blob) => void;

  constructor(show: (image: Blob) => void) { this.show = show; }

  push(image: Blob) {
    const now = performance.now();
    const gap = now - this.previous;
    if (this.previous >= 0 && gap > 0 && gap < 250) {
      this.interval = Math.max(31, Math.min(105, 0.85 * this.interval + 0.15 * gap));
    }
    this.previous = now;
    this.queue.push({ image, arrived: now });
    if (this.queue.length > 4) this.queue.shift();
    if (!this.timer) this.timer = setTimeout(this.present, 65);
  }

  private present = () => {
    this.timer = undefined;
    const now = performance.now();
    while (this.queue.length > 1 && now - this.queue[0].arrived > 125) this.queue.shift();
    const frame = this.queue.shift();
    if (!frame) return;
    this.show(frame.image);
    const delay = this.interval * (this.queue.length >= 3 ? 0.85 : 1);
    this.timer = setTimeout(this.present, delay);
  };

  close() {
    clearTimeout(this.timer);
    this.timer = undefined;
    const last = this.queue.pop();
    if (last) this.show(last.image);
    this.queue = [];
  }
}
