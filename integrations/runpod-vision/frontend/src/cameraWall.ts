export const wallSize = 4;

export function cameraIds(prefix: string, count: number) {
  const name = prefix.trim();
  if (!name || name.length > 128) throw new Error('Enter a camera ID up to 128 characters.');
  if (!count || count > wallSize) throw new Error('Choose one to four videos.');
  const ids = Array.from({length: count}, (_, index) => index ? name + '-' + (index + 1) : name);
  if (ids.some(id => id.length > 128)) throw new Error('Shorten the camera ID to leave room for a number.');
  return ids;
}

export function addToWall(current: string[], added: string[]) {
  const next = [...new Set([...added, ...current])];
  if (next.length > wallSize) throw new Error('Hide a camera before adding another. Monitoring continues when hidden.');
  return next;
}
