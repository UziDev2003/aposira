import { memo, useState } from 'react';
import report from './poselift.json';

function peak(scores: number[]) {
  return scores.indexOf(Math.max(...scores));
}

export const MotionExamples = memo(function MotionExamples() {
  const [index, setIndex] = useState(0);
  const clip = report.clips[index];
  const [frame, setFrame] = useState(() => peak(clip.scores));
  const x = (i: number) => (i + 0.5) * 1000 / clip.mask.length;
  const method = report.metrics.scores;
  return <details className="card vision-panel motion-examples">
    <summary>Motion examples · PoseLift <span className="badge green">Research data</span></summary>
    <p>Explore {report.testClips} public sequences from {report.cameras} cameras. These examples stay separate from live alerts and store records.</p>
    <div className="motion-controls">
      <label>PoseLift sequence
        <select value={index} onChange={event => {
          const next = Number(event.target.value);
          setIndex(next);
          setFrame(peak(report.clips[next].scores));
        }}>
          {report.clips.map((item, i) => <option key={item.id} value={i}>
            {item.id} · {item.mask.includes(1) ? 'Event labeled' : 'Normal shopping'}
          </option>)}
        </select>
      </label>
      <div><span>APOSIRA motion score</span><strong>{clip.scores[frame]} / 100</strong></div>
      <div><span>PoseLift label</span><strong>{clip.mask[frame] ? 'Event marked' : 'No event marked'}</strong></div>
      <button type="button" className="button" onClick={() => setFrame(peak(clip.scores))}>Jump to peak</button>
    </div>
    <svg role="img" aria-label="APOSIRA motion score in green. Shaded bands mark the event frames labeled by PoseLift."
      viewBox="0 0 1000 112" preserveAspectRatio="none">
      {clip.mask.map((value, i) => value === 1 && !clip.mask[i-1] && <rect key={i}
        x={x(i - 0.5)} width={1000 * (clip.mask.indexOf(0, i) < 0 ? clip.mask.length - i : clip.mask.indexOf(0, i) - i) / clip.mask.length}
        height={112} fill="#fce6bf"/>)}
      <path d="M0 56H1000" stroke="#cedbd2" strokeDasharray="5 5"/>
      <polyline points={clip.scores.map((score, i) => x(i) + ',' + (106-score)).join(' ')}
        stroke="#187350" strokeWidth={2.5} vectorEffect="non-scaling-stroke" fill="none"/>
      <path d={'M' + x(frame) + ' 0v112'} stroke="#1b332a" strokeWidth="2" vectorEffect="non-scaling-stroke"/>
    </svg>
    <input type="range" aria-label="Inspect frame" min={0} max={clip.mask.length - 1} value={frame}
      onChange={event => setFrame(Number(event.target.value))}/>
    <div className="motion-key"><span>Frame {frame + 1} of {clip.mask.length} · {(frame / 15).toFixed(2)} s</span>
      <span>Green line · motion score</span><span>Amber shading · labeled event</span></div>
    <p>The score ranks movement for review. It cannot establish theft or trigger an alert on its own. Zero includes frames with insufficient observations.</p>
    <p>For each example, APOSIRA trained on other cameras and scored the current and preceding poses. Try normal sequence 03_0247 to see a high score without a labeled event.</p>
    <p>Across {report.frames.toLocaleString('en-US')} frames, the motion model achieved {method.auroc.toFixed(3)} AUROC and {method.ap.toFixed(3)} average precision. These measure frame ranking only.</p>
    <small>Adapted from <a href="https://github.com/TeCSAR-UNCC/PoseLift" target="_blank" rel="noreferrer">PoseLift by Rashvand et al.</a> · <a href="./PoseLift-LICENSE.txt">License</a></small>
  </details>;
});
