// ─────────────────────────────────────────────────────────────────────────────
// Shot tracker — TypeScript port of the shot-detection heuristics from
// improved_detector2.ipynb (basket-5th-phase). Pure math, no React Native deps.
//
// Pipeline per frame: feed detected balls + rims → physics-based ball tracking →
// pick the best ball → decide if it is heading toward a rim (shot trigger) →
// drive a shot state machine that counts attempts and resolves make/miss.
//
// Scope: COUNT ONLY. The engine counts a shot when it ends (ball passes below
// the rim / hold timeout). Make/miss is intentionally NOT computed here — that
// was geometry/classifier work that is out of scope for the on-device counter.
//
// All coordinates are in pixels of the working frame (the caller scales the
// detector's normalized boxes into this space — see ShotEngine constructor).
// ─────────────────────────────────────────────────────────────────────────────

export type Box = [number, number, number, number]; // x1, y1, x2, y2
export type Point = [number, number]; // x, y (screen coords, y down)

export interface Detection {
  bbox: Box;
  center: Point;
  conf: number;
}

// history tuple: [x, y, frameIdx, w, h]
type Hist = [number, number, number, number, number];

interface BallTrack {
  bbox: Box;
  center: Point;
  conf: number;
  history: Hist[];
  lastSeen: number;
}

interface RimTrack {
  bbox: Box;
  center: Point;
  conf: number;
}

// ── Tunable constants (defaults mirror the notebook; calibrated for 30 fps at
// the original video resolution — see SHOT_DETECTION_PLAN.md gotcha A: these may
// need scaling by frame gap / resolution when running on the 640² frames). ──
export const SHOT_CONFIG = {
  RIM_MOVEMENT_THRESHOLD: 50,
  RIM_UPDATE_INTERVAL: 5,
  BALL_MATCH_DISTANCE: 150,
  MAX_HISTORY: 20,
  BALL_MAX_MISSING_FRAMES: 30,
  MAX_SHOT_FRAMES: 90, // ~3 s at 30 fps
  REAPPEAR_WINDOW: 15,
  RIM_VALID_MARGIN_X: 50,
  RIM_VALID_MARGIN_Y: 150,
  CLASSIFIER_EXPANSION: 1.7,
  BALL_CONF: 0.3,
};

const dist = (ax: number, ay: number, bx: number, by: number) =>
  Math.sqrt((ax - bx) ** 2 + (ay - by) ** 2);

const avg = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);

// ── Physics scoring: how well a detection matches a tracked ball's history ──
function scoreCandidate(
  history: Hist[], ballX: number, ballY: number, ballW: number, ballH: number,
  frameIdx: number, maxDistance: number,
): number | null {
  const [lastX, lastY, lastFrame, lastW] = history[history.length - 1];
  const d = dist(ballX, ballY, lastX, lastY);
  if (d >= maxDistance) return null; // hard reject — too far
  if (history.length < 3) return d; // not enough history for physics

  const framesGap = Math.max(frameIdx - lastFrame, 1);

  const vxHist: number[] = [];
  const vyHist: number[] = [];
  for (let i = 0; i < history.length - 1; i++) {
    vxHist.push(history[i + 1][0] - history[i][0]);
    vyHist.push(history[i + 1][1] - history[i][1]);
  }
  const avgVx = avg(vxHist.slice(-3));
  const avgVy = avg(vyHist.slice(-3));

  const predX = lastX + avgVx * framesGap;
  const predY = lastY + avgVy * framesGap;
  const predDistance = dist(ballX, ballY, predX, predY);

  let penalty = 0;

  // Acceleration penalty — gravity means vy grows gradually
  const accelHist: number[] = [];
  for (let i = 0; i < vyHist.length - 1; i++) accelHist.push(vyHist[i + 1] - vyHist[i]);
  const avgAy = avg(accelHist.slice(-2));
  const currentAy = ballY - lastY - avgVy;
  const accelDiff = Math.abs(currentAy - avgAy);
  if (accelDiff > 10) penalty += accelDiff * 5;

  // Direction penalty
  const currVx = ballX - lastX;
  const currVy = ballY - lastY;
  const magAvg = Math.sqrt(avgVx ** 2 + avgVy ** 2);
  const magCurr = Math.sqrt(currVx ** 2 + currVy ** 2);
  if (magAvg > 0 && magCurr > 0) {
    const cosAngle = (avgVx * currVx + avgVy * currVy) / (magAvg * magCurr);
    penalty += (1 - cosAngle) * 30;
  }

  // Size consistency penalty (bbox diagonal)
  if (lastW > 0 && ballW > 0) {
    const sizeHist = history.map(h => Math.sqrt(h[3] ** 2 + h[4] ** 2));
    const sizeVel: number[] = [];
    for (let i = 0; i < sizeHist.length - 1; i++) sizeVel.push(sizeHist[i + 1] - sizeHist[i]);
    const avgSizeV = avg(sizeVel.slice(-3));
    const currSize = Math.sqrt(ballW ** 2 + ballH ** 2);
    const expectedSize = sizeHist[sizeHist.length - 1] + avgSizeV * framesGap;
    const sizeDiff = Math.abs(currSize - expectedSize);
    const sizeThreshold = sizeHist[sizeHist.length - 1] * 0.25;
    if (sizeDiff > sizeThreshold) penalty += (sizeDiff - sizeThreshold) * 0.5;
  }

  const score = predDistance + penalty;
  return score < maxDistance * 2 ? score : null;
}

function matchBallsWithPhysics(
  detectedBalls: Detection[], trackedBalls: Map<number, BallTrack>, frameIdx: number,
  maxDistance: number,
): Map<number, number | null> {
  const candidates = new Map<number, [number, number][]>(); // detIdx → [ballId, score][]

  detectedBalls.forEach((ball, detIdx) => {
    const [ballX, ballY] = ball.center;
    const ballW = ball.bbox[2] - ball.bbox[0];
    const ballH = ball.bbox[3] - ball.bbox[1];
    const list: [number, number][] = [];

    trackedBalls.forEach((info, ballId) => {
      if (frameIdx - info.lastSeen > 5) return;
      const score = scoreCandidate(info.history, ballX, ballY, ballW, ballH, frameIdx, maxDistance);
      if (score !== null) list.push([ballId, score]);
    });
    list.sort((a, b) => a[1] - b[1]);
    candidates.set(detIdx, list);
  });

  const matches = new Map<number, number | null>();
  const usedIds = new Set<number>();
  // Resolve detections with fewest candidates first
  const order = [...candidates.keys()].sort(
    (a, b) => candidates.get(a)!.length - candidates.get(b)!.length,
  );
  for (const detIdx of order) {
    let matched: number | null = null;
    for (const [ballId] of candidates.get(detIdx)!) {
      if (!usedIds.has(ballId)) {
        matched = ballId;
        usedIds.add(ballId);
        break;
      }
    }
    matches.set(detIdx, matched);
  }
  return matches;
}

function updateBallTracking(
  detectedBalls: Detection[], trackedBalls: Map<number, BallTrack>, nextBallId: number,
  frameIdx: number, maxDistance: number, maxHistory: number, maxMissing: number,
): number {
  const matches = matchBallsWithPhysics(detectedBalls, trackedBalls, frameIdx, maxDistance);

  detectedBalls.forEach((ball, detIdx) => {
    const [ballX, ballY] = ball.center;
    const bw = ball.bbox[2] - ball.bbox[0];
    const bh = ball.bbox[3] - ball.bbox[1];
    const ballId = matches.get(detIdx) ?? null;

    if (ballId === null) {
      trackedBalls.set(nextBallId, {
        bbox: ball.bbox, center: ball.center, conf: ball.conf,
        history: [[ballX, ballY, frameIdx, bw, bh]], lastSeen: frameIdx,
      });
      nextBallId += 1;
    } else {
      const t = trackedBalls.get(ballId)!;
      t.bbox = ball.bbox;
      t.center = ball.center;
      t.conf = ball.conf;
      t.history.push([ballX, ballY, frameIdx, bw, bh]);
      if (t.history.length > maxHistory) t.history.shift();
      t.lastSeen = frameIdx;
    }
  });

  for (const [bid, info] of [...trackedBalls.entries()]) {
    if (frameIdx - info.lastSeen > maxMissing) trackedBalls.delete(bid);
  }
  return nextBallId;
}

function updateRimTracking(
  detectedRims: Detection[], trackedRims: Map<number, RimTrack>, nextRimId: number,
  frameIdx: number, movementThreshold: number, updateInterval: number,
): number {
  for (const rim of detectedRims) {
    let matched = false;
    for (const [rimId, tracked] of trackedRims) {
      if (dist(rim.center[0], rim.center[1], tracked.center[0], tracked.center[1]) < movementThreshold) {
        if (frameIdx % updateInterval === 0) trackedRims.set(rimId, rim);
        matched = true;
        break;
      }
    }
    if (!matched) {
      trackedRims.set(nextRimId, rim);
      nextRimId += 1;
    }
  }
  return nextRimId;
}

function selectBestBallId(
  trackedBalls: Map<number, BallTrack>, frameIdx: number, previousBestBallId: number | null,
  minHistory = 5, maxJump = 80, minDisplacement = 15,
): number | null {
  const active = new Map<number, BallTrack>();
  for (const [bid, info] of trackedBalls) if (frameIdx - info.lastSeen <= 5) active.set(bid, info);
  if (active.size === 0) return null;

  const established = new Map<number, BallTrack>();
  for (const [bid, info] of active) if (info.history.length >= minHistory) established.set(bid, info);

  // Keep previous best if still active and consistent
  if (previousBestBallId !== null && established.has(previousBestBallId)) {
    const history = established.get(previousBestBallId)!.history;
    const recent = history.slice(-5);
    const jumps: number[] = [];
    for (let i = 0; i < recent.length - 1; i++)
      jumps.push(dist(recent[i + 1][0], recent[i + 1][1], recent[i][0], recent[i][1]));
    const displacement = dist(recent[recent.length - 1][0], recent[recent.length - 1][1], recent[0][0], recent[0][1]);
    if (jumps.every(j => j < maxJump) && displacement >= minDisplacement) return previousBestBallId;
  }

  // Previous best disappeared — does a new ID continue its path?
  if (previousBestBallId !== null && trackedBalls.has(previousBestBallId) && !established.has(previousBestBallId)) {
    const prevInfo = trackedBalls.get(previousBestBallId)!;
    const ph = prevInfo.history;
    if (ph.length >= 2) {
      const lx = ph[ph.length - 1][0];
      const ly = ph[ph.length - 1][1];
      const vx = ph[ph.length - 1][0] - ph[ph.length - 2][0];
      const vy = ph[ph.length - 1][1] - ph[ph.length - 2][1];
      const framesGone = frameIdx - prevInfo.lastSeen;
      const predX = lx + vx * framesGone;
      const predY = ly + vy * framesGone;
      let bestContinuation: number | null = null;
      let bestDist = maxJump * 2;
      for (const [bid, info] of active) {
        const d = dist(info.center[0], info.center[1], predX, predY);
        if (d < bestDist) {
          bestDist = d;
          bestContinuation = bid;
        }
      }
      if (bestContinuation !== null) return bestContinuation;
    }
  }

  if (established.size === 1) return [...established.keys()][0];
  if (established.size === 0) return null;

  // Multiple candidates — rank by consistency, displacement, history length
  const candidates: [number, number, number, number][] = []; // id, avgJump, displacement, histLen
  for (const [ballId, info] of established) {
    const history = info.history;
    const recent = history.slice(-5);
    const jumps: number[] = [];
    for (let i = 0; i < recent.length - 1; i++)
      jumps.push(dist(recent[i + 1][0], recent[i + 1][1], recent[i][0], recent[i][1]));
    const avgJump = avg(jumps);
    const displacement = dist(recent[recent.length - 1][0], recent[recent.length - 1][1], recent[0][0], recent[0][1]);
    if (displacement < minDisplacement) continue;
    if (jumps.some(j => j >= maxJump)) continue;
    candidates.push([ballId, avgJump, displacement, history.length]);
  }
  if (candidates.length === 0) return null;
  // low avgJump wins, then high displacement, then long history
  candidates.sort((a, b) => (a[1] - b[1]) || (b[2] - a[2]) || (b[3] - a[3]));
  return candidates[0][0];
}

function selectTargetRim(
  trackedBalls: Map<number, BallTrack>, bestBallId: number | null, trackedRims: Map<number, RimTrack>,
  frameIdx: number, minHistory = 5,
): number | null {
  if (bestBallId === null || !trackedBalls.has(bestBallId)) return null;
  const ballHistory = trackedBalls.get(bestBallId)!.history;
  if (ballHistory.length < minHistory) return null;

  const currentX = ballHistory[ballHistory.length - 1][0];
  const currentY = ballHistory[ballHistory.length - 1][1];

  const velocitiesY: number[] = [];
  for (let i = Math.max(0, ballHistory.length - 4); i < ballHistory.length - 1; i++)
    velocitiesY.push(-(ballHistory[i + 1][1] - ballHistory[i][1]));
  if (velocitiesY.length === 0) return null;
  const avgVy = avg(velocitiesY);
  if (avgVy >= 0) return null; // ball must be moving up

  const rimScores: [number, number][] = [];
  for (const [rimId, rimInfo] of trackedRims) {
    const [rimCx, rimCy] = rimInfo.center;
    const dx = currentX - rimCx;
    const dy = currentY - rimCy;
    const currentDistance = Math.sqrt(dx ** 2 + dy ** 2);
    const angleDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
    const angleClockwise = ((90 - angleDeg) % 360 + 360) % 360;
    const isAboveRim = angleClockwise >= 90 && angleClockwise <= 270;
    if (!isAboveRim) continue;

    const distances: number[] = [];
    for (const point of ballHistory.slice(-5)) distances.push(dist(point[0], point[1], rimCx, rimCy));
    const distanceVelocities: number[] = [];
    for (let i = 0; i < distances.length - 1; i++) distanceVelocities.push(distances[i + 1] - distances[i]);
    const avgDistanceVelocity = avg(distanceVelocities);
    if (avgDistanceVelocity >= 0) continue; // must be approaching

    const angleScore = Math.abs(180 - angleClockwise) / 90.0;
    const distanceScore = currentDistance / 500.0;
    const approachScore = Math.abs(avgDistanceVelocity) / 20.0;
    const totalScore = distanceScore * 0.4 + angleScore * 0.3 + (1.0 / (approachScore + 0.1)) * 0.3;
    rimScores.push([rimId, totalScore]);
  }
  if (rimScores.length === 0) return null;
  rimScores.sort((a, b) => a[1] - b[1]);
  return rimScores[0][0]; // lowest score wins
}

function isBallInValidZone(ballCenter: Point, rimBbox: Box, cfg: typeof SHOT_CONFIG): boolean {
  const [bx, by] = ballCenter;
  const [rx1, , rx2, ry2] = rimBbox;
  return bx > rx1 - cfg.RIM_VALID_MARGIN_X && bx < rx2 + cfg.RIM_VALID_MARGIN_X && by > ry2 && by < ry2 + cfg.RIM_VALID_MARGIN_Y;
}

export interface ShotState {
  shots: number; // attempts started + resolved (count only — no make/miss)
  shotActive: boolean;
  bestBallId: number | null;
  targetRimId: number | null;
  frameIdx: number;
  // Geometry of the currently-tracked ball/rim, for optional overlay (pixel space)
  ballBox: Box | null;
  rimBox: Box | null;
  done?: boolean;
}

interface Shot {
  shotId: number;
  startFrame: number;
  ballId: number;
  rimId: number;
  classifierCropBbox: Box;
  holdStartFrame: number | null;
}

// ── Per-clip stateful engine: feed it detections frame by frame ──
export class ShotEngine {
  private trackedRims = new Map<number, RimTrack>();
  private trackedBalls = new Map<number, BallTrack>();
  private nextRimId = 1;
  private nextBallId = 1;
  private previousBestBallId: number | null = null;
  private previousTargetRimId: number | null = null;
  private lastShotEndFrame = 0;
  private lastShotRimId: number | null = null;
  private ballResetBelowRim = true;
  private cfg = SHOT_CONFIG;

  private currentShot: Shot | null = null;
  private nextShotId = 1;
  private shotsCompleted = 0; // count only — make/miss is not tracked
  private shotCooldownFrames: number;

  constructor(private frameW: number, private frameH: number, fps = 30) {
    this.shotCooldownFrames = Math.floor(fps / 3);
  }

  get shotCount() { return this.shotsCompleted; }

  process(balls: Detection[], rims: Detection[], frameIdx: number): ShotState {
    const cfg = this.cfg;

    // During an active shot, accept lower-confidence balls inside the rim crop.
    let activeBalls = balls;
    if (this.currentShot) {
      const [cx1, cy1, cx2, cy2] = this.currentShot.classifierCropBbox;
      activeBalls = balls.filter(
        b => b.conf >= cfg.BALL_CONF || (b.center[0] >= cx1 && b.center[0] <= cx2 && b.center[1] >= cy1 && b.center[1] <= cy2),
      );
    }

    this.nextRimId = updateRimTracking(
      rims, this.trackedRims, this.nextRimId, frameIdx, cfg.RIM_MOVEMENT_THRESHOLD, cfg.RIM_UPDATE_INTERVAL,
    );
    this.nextBallId = updateBallTracking(
      activeBalls, this.trackedBalls, this.nextBallId, frameIdx,
      cfg.BALL_MATCH_DISTANCE, cfg.MAX_HISTORY, cfg.BALL_MAX_MISSING_FRAMES,
    );

    const bestBallId = selectBestBallId(this.trackedBalls, frameIdx, this.previousBestBallId);
    this.previousBestBallId = bestBallId;

    // Rim subset used for targeting
    let activeRims = this.trackedRims;
    if (this.currentShot && this.trackedRims.has(this.currentShot.rimId)) {
      activeRims = new Map([[this.currentShot.rimId, this.trackedRims.get(this.currentShot.rimId)!]]);
    }

    // Target rim, gated by the ball having reset below the rim since last shot
    let targetRimId: number | null = null;
    if (this.currentShot) {
      targetRimId = this.currentShot.rimId;
    } else if (bestBallId !== null) {
      if (!this.ballResetBelowRim) {
        const refRimId = this.lastShotRimId;
        if (refRimId !== null && this.trackedRims.has(refRimId) && this.trackedBalls.has(bestBallId)) {
          const ry2 = this.trackedRims.get(refRimId)!.bbox[3];
          if (this.trackedBalls.get(bestBallId)!.center[1] > ry2) this.ballResetBelowRim = true;
        }
      }
      if (this.ballResetBelowRim) {
        targetRimId = selectTargetRim(this.trackedBalls, bestBallId, activeRims, frameIdx);
      }
    }

    this.updateShotState(frameIdx, bestBallId, targetRimId);

    const ballBox = bestBallId !== null && this.trackedBalls.has(bestBallId)
      ? this.trackedBalls.get(bestBallId)!.bbox : null;
    const rimBox = targetRimId !== null && this.trackedRims.has(targetRimId)
      ? this.trackedRims.get(targetRimId)!.bbox : null;

    return {
      shots: this.shotCount,
      shotActive: this.currentShot !== null, bestBallId, targetRimId, frameIdx, ballBox, rimBox,
    };
  }

  private startShot(frameIdx: number, ballId: number, rimId: number, crop: Box) {
    this.currentShot = {
      shotId: this.nextShotId, startFrame: frameIdx, ballId, rimId,
      classifierCropBbox: crop, holdStartFrame: null,
    };
    this.nextShotId += 1;
  }

  // Count the shot and reset state. Make/miss is intentionally not computed.
  private endShot(frameIdx: number) {
    if (!this.currentShot) return;
    this.shotsCompleted += 1;
    this.lastShotEndFrame = frameIdx;
    this.lastShotRimId = this.currentShot.rimId;
    this.ballResetBelowRim = false;
    this.currentShot = null;
  }

  private updateShotState(frameIdx: number, bestBallId: number | null, targetRimId: number | null) {
    const cfg = this.cfg;

    // ── Shot start ──
    if (this.previousTargetRimId === null && targetRimId !== null) {
      if (frameIdx - this.lastShotEndFrame >= this.shotCooldownFrames && !this.currentShot && bestBallId !== null && this.trackedBalls.has(bestBallId)) {
        const rimBbox = this.trackedRims.get(targetRimId)!.bbox;
        const [rx1, ry1, rx2, ry2] = rimBbox;
        const cx = Math.floor((rx1 + rx2) / 2);
        const cy = Math.floor((ry1 + ry2) / 2);
        const w = rx2 - rx1;
        const h = ry2 - ry1;
        const halfW = Math.floor((w * cfg.CLASSIFIER_EXPANSION) / 2);
        const halfH = Math.floor((h * cfg.CLASSIFIER_EXPANSION) / 2);
        const crop: Box = [
          Math.max(0, cx - halfW), Math.max(0, cy - halfH),
          Math.min(this.frameW, cx + halfW), Math.min(this.frameH, cy + halfH),
        ];

        const bb = this.trackedBalls.get(bestBallId)!.bbox;
        const bw = bb[2] - bb[0];
        const bh = bb[3] - bb[1];
        const ballDiag = Math.sqrt(bw ** 2 + bh ** 2);
        const rimDiag = Math.sqrt((rx2 - rx1) ** 2 + (ry2 - ry1) ** 2);
        const rimCx = Math.floor((rx1 + rx2) / 2);
        const ballCx = Math.floor((bb[0] + bb[2]) / 2);
        const rimWidth = rx2 - rx1;
        const xDistance = Math.abs(ballCx - rimCx);

        // Perspective guards: ball must be near the rim and not bigger than it
        if (xDistance <= rimWidth * 3 && ballDiag <= rimDiag * 0.8) {
          this.startShot(frameIdx, bestBallId, targetRimId, crop);
          this.previousTargetRimId = targetRimId;
        }
      }
    } else {
      this.previousTargetRimId = targetRimId;
    }

    // ── Shot end ──
    if (this.currentShot) {
      const shot = this.currentShot;
      const rimBbox = this.trackedRims.get(shot.rimId)?.bbox;
      if (rimBbox) {
        const [, , , ry2] = rimBbox;
        if (bestBallId !== null && this.trackedBalls.has(bestBallId)) {
          if (this.trackedBalls.get(bestBallId)!.center[1] > ry2) this.resolveShot(frameIdx, bestBallId);
        } else if (this.trackedBalls.has(shot.ballId)) {
          const missing = frameIdx - this.trackedBalls.get(shot.ballId)!.lastSeen;
          if (missing > cfg.REAPPEAR_WINDOW) {
            for (const info of this.trackedBalls.values()) {
              if (isBallInValidZone(info.center, rimBbox, cfg)) { this.resolveShot(frameIdx, bestBallId); break; }
            }
          }
        }
      }
      if (this.currentShot && frameIdx - this.currentShot.startFrame > cfg.MAX_SHOT_FRAMES) {
        this.resolveShot(frameIdx, bestBallId);
      }
    }
  }

  private resolveShot(frameIdx: number, bestBallId: number | null) {
    const shot = this.currentShot!;
    const rimBbox = this.trackedRims.get(shot.rimId)?.bbox;
    if (!rimBbox) { this.endShot(frameIdx); return; }
    const [rx1, , rx2, ry2] = rimBbox;

    // Guard: ball must have passed below the rim before counting
    let ballToCheck: number | null = null;
    if (bestBallId !== null && this.trackedBalls.has(bestBallId)) ballToCheck = bestBallId;
    else if (this.trackedBalls.has(shot.ballId)) ballToCheck = shot.ballId;
    else return; // hold open

    const ballHistory = this.trackedBalls.get(ballToCheck)!.history;
    const lastY = ballHistory[ballHistory.length - 1][1];
    if (lastY < ry2) {
      // Ball still above rim — hold, unless it's clearly moving away
      if (shot.holdStartFrame === null) shot.holdStartFrame = frameIdx;
      const holdHistory = ballHistory.filter(h => h[2] >= shot.holdStartFrame!);
      if (holdHistory.length >= 3) {
        const rimCx = Math.floor((rx1 + rx2) / 2);
        const recentX = holdHistory.slice(-3).map(h => h[0]);
        const ballInsideRim = recentX[recentX.length - 1] >= rx1 && recentX[recentX.length - 1] <= rx2;
        if (!ballInsideRim) {
          let movingAway = true;
          for (let i = 0; i < recentX.length - 1; i++)
            if (!(Math.abs(recentX[i + 1] - rimCx) > Math.abs(recentX[i] - rimCx))) movingAway = false;
          if (movingAway) { this.endShot(frameIdx); return; }
        }
      }
      return; // keep holding
    }

    // Ball has passed below the rim → the attempt is over → count it.
    this.endShot(frameIdx);
  }
}
