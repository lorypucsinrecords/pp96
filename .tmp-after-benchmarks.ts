import { performance } from 'node:perf_hooks';
import { PreampMtr642, MTR_642_PREAMP_SPEC } from './src/dsp/preamps/PreampMtr642';
import { EqMtr642 } from './src/dsp/equalizers/EqMtr642';
import { BiquadFilter } from './src/dsp/filters/BiquadFilter';
import { Mtr642MixerUnit, createDefaultMtr642SessionState } from './src/machines/mtr642/Mtr642MixerUnit';

const db = (x: number) => 20 * Math.log10(Math.max(x, 1e-15));

// --- D1: Gain step before vs after ---
console.log('=== D1: GAIN STEP 0 -> +12 dB (x=0.05) ===');
for (const sr of [44100, 48000]) {
  const pre = new PreampMtr642(0, false, 0, sr);
  for (let i = 0; i < 64; i++) pre.processSample(0.05, false);
  const y0 = pre.processSample(0.05, false);
  pre.setGainDb(12, false);
  let maxJumpDb = 0, prev = y0, y1 = 0, t99 = -1;
  const target = 0.05 * Math.pow(10, 12 / 20);
  for (let n = 1; n <= 4000; n++) {
    const y = pre.processSample(0.05, false);
    if (n === 1) y1 = y;
    maxJumpDb = Math.max(maxJumpDb, Math.abs(db(y / prev)));
    if (t99 < 0 && y >= y0 + 0.99 * (target - y0)) t99 = n;
    prev = y;
  }
  console.log(`  sr=${sr}: y0=${y0.toFixed(6)} y1=${y1.toFixed(6)} firstJump=${db(y1/y0).toFixed(3)} dB maxStep=${maxJumpDb.toFixed(3)} dB t99=${t99} smp (${(t99/sr*1000).toFixed(2)} ms) final=${prev.toFixed(6)}`);
}

// --- D2: 6-ch Gaussian Noise Statistics, Correlation, Reset & PSD ---
console.log('\n=== D2: 6-CH NOISE STATISTICS (N=65536 @ 48kHz) ===');
const N2 = 65536;
const chBufs: Float64Array[] = [];
for (let ch = 0; ch < 6; ch++) {
  const pre = new PreampMtr642(0, false, ch, 48000);
  const buf = new Float64Array(N2);
  let mean = 0, m2 = 0, m4 = 0, peak = 0;
  for (let n = 0; n < N2; n++) {
    const y = pre.processSample(0, true);
    buf[n] = y; mean += y;
  }
  mean /= N2;
  for (let n = 0; n < N2; n++) {
    const d = buf[n] - mean;
    const d2 = d * d;
    m2 += d2; m4 += d2 * d2;
    peak = Math.max(peak, Math.abs(buf[n]));
  }
  const std = Math.sqrt(m2 / N2);
  const kurt = (m4 / N2) / (std * std * std * std);
  const errDb = db(std / MTR_642_PREAMP_SPEC.approxNoiseFloorRms.value);
  console.log(`  ch${ch}: rms=${std.toExponential(4)} (${db(std).toFixed(2)} dBFS, err=${errDb>=0?'+':''}${errDb.toFixed(2)} dB) kurt=${kurt.toFixed(3)} crest=${db(peak/std).toFixed(2)} dB`);
  chBufs.push(buf);
}
const corr = (a: Float64Array, b: Float64Array) => {
  let ma=0, mb=0;
  for (let i=0;i<a.length;i++){ma+=a[i];mb+=b[i];}
  ma/=a.length; mb/=b.length;
  let num=0, da=0, db2=0;
  for (let i=0;i<a.length;i++){const xa=a[i]-ma, xb=b[i]-mb; num+=xa*xb; da+=xa*xa; db2+=xb*xb;}
  return num/Math.sqrt(da*db2);
};
let maxCorr = 0;
for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) maxCorr = Math.max(maxCorr, Math.abs(corr(chBufs[i], chBufs[j])));
console.log(`  max|corr| across 15 pairs: ${maxCorr.toFixed(5)}`);

// PSD flatness (low 0..10k vs high 10k..20k vs edge 20k..24k) on ch0
const psdBand = (buf: Float64Array, fLo: number, fHi: number, sr: number) => {
  const nF = 20, L = 16384;
  let sum = 0;
  for (let k = 0; k < nF; k++) {
    const f = fLo + (fHi - fLo) * (k + 0.5) / nF;
    const w = 2 * Math.PI * f / sr;
    let re = 0, im = 0;
    for (let n = 0; n < L; n++) { re += buf[n] * Math.cos(w * n); im -= buf[n] * Math.sin(w * n); }
    sum += (re * re + im * im) / L;
  }
  return 10 * Math.log10(sum / nF);
};
const pLow = psdBand(chBufs[0], 500, 10000, 48000);
const pMid = psdBand(chBufs[0], 10000, 20000, 48000);
const pEdge = psdBand(chBufs[0], 21000, 23800, 48000);
console.log(`  ch0 PSD: 0.5-10k=${pLow.toFixed(2)} dB | 10-20k=${pMid.toFixed(2)} dB (diff=${(pMid-pLow).toFixed(2)} dB) | 21-23.8k=${pEdge.toFixed(2)} dB (diff=${(pEdge-pLow).toFixed(2)} dB)`);

// Also check RMS if noise were bypassed from OS4 (pure white input RMS)
const pre0 = new PreampMtr642(0, false, 0, 48000);
const bBefore = new Float64Array(4096);
for (let i = 0; i < 4096; i++) bBefore[i] = pre0.processSample(0, true);
pre0.reset();
const bAfter = new Float64Array(4096);
for (let i = 0; i < 4096; i++) bAfter[i] = pre0.processSample(0, true);
console.log(`  reset() non-resync corr=${corr(bBefore, bAfter).toFixed(5)} firstDiff=${bBefore[0] !== bAfter[0]}`);

// --- D3: Aliasing & CPU Cost ---
console.log('\n=== D3: ALIASING & SATURATION (OS4 HIIR6 + OPT2+2) ===');
const aliasMeasure = (sr: number, f: number, a: number) => {
  const pre = new PreampMtr642(0, false, 0, sr);
  const N = 8192, skip = 1024;
  const bin = Math.round(f * N / sr);
  const fExact = bin * sr / N;
  const buf = new Float64Array(N);
  const w = 2 * Math.PI * fExact / sr;
  for (let n = 0; n < N + skip; n++) {
    const y = pre.processSample(a * Math.sin(w * n), false);
    if (n >= skip) buf[n - skip] = y;
  }
  const harm = new Set<number>();
  for (let h = 3; h <= 21; h += 2) if (h * fExact < sr / 2) harm.add(h * bin);
  let fundP = 0, harmP = 0, aliasP = 0;
  for (let k = 1; k < N / 2; k++) {
    let re = 0, im = 0;
    const wk = 2 * Math.PI * k / N;
    for (let n = 0; n < N; n++) { re += buf[n] * Math.cos(wk * n); im -= buf[n] * Math.sin(wk * n); }
    const p = re * re + im * im;
    if (k === bin) fundP += p;
    else if (harm.has(k)) harmP += p;
    else aliasP += p;
  }
  return {
    fundDb: db(Math.sqrt(fundP) * 2 / N / a),
    thdPct: 100 * Math.sqrt(harmP / Math.max(fundP, 1e-30)),
    aliasDbc: 10 * Math.log10(Math.max(aliasP, 1e-30) / Math.max(fundP, 1e-30)),
  };
};
for (const sr of [44100, 48000]) {
  for (const [f, a] of [[1000, 0.1], [10000, 1.0], [10000, 2.0], [15000, 1.0], [15000, 2.0]]) {
    const r = aliasMeasure(sr, f, a);
    console.log(`  sr=${sr} f=${String(f).padStart(5)} a=${a.toFixed(1)}: fund=${r.fundDb.toFixed(3)} dB thd=${r.thdPct.toFixed(3)}% alias=${r.aliasDbc.toFixed(1)} dBc`);
  }
}

// CPU cost: 1 s of 6-ch audio @ 48 kHz (288,000 samples)
const stCpu = createDefaultMtr642SessionState();
const unitCpu = new Mtr642MixerUnit({ sampleRate: 48000, initialState: stCpu });
const cpuIn = { channelInputs: [0.1, 0.1, 0.1, 0.1, 0.1, 0.1] as const, tapeReturns: [0.1, 0.1, 0.1, 0.1] as const, aux2ReturnIn: 0, twoTrackInL: 0, twoTrackInR: 0 };
// warmup
for (let i = 0; i < 4096; i++) unitCpu.processSample(cpuIn, true);
const tStart = performance.now();
let sink = 0;
for (let i = 0; i < 48000; i++) sink += unitCpu.processSample(cpuIn, true).stereoOutL;
const fullMs = performance.now() - tStart;

const presCpu = [0,1,2,3,4,5].map(ch => new PreampMtr642(0, false, ch, 48000));
const tPreStart = performance.now();
for (let i = 0; i < 48000; i++) for (let ch = 0; ch < 6; ch++) sink += presCpu[ch].processSample(0.1, true);
const preMs = performance.now() - tPreStart;

const rawTanhStart = performance.now();
for (let i = 0; i < 48000; i++) for (let ch = 0; ch < 6; ch++) sink += Math.tanh((0.1 + 0.000032) / 1.35) * 1.35;
const rawMs = performance.now() - rawTanhStart;
console.log(`\n=== CPU COST (1 s, 6 ch @ 48 kHz = 288,000 samples, sink=${sink.toFixed(1)}) ===`);
console.log(`  6x PreampMtr642 (OS4 + Box-Muller + D1): ${preMs.toFixed(2)} ms (${(preMs/10).toFixed(2)}% of 1 core)`);
console.log(`  Full Mtr642MixerUnit (6 pre + 6 EQ + buses): ${fullMs.toFixed(2)} ms (${(fullMs/10).toFixed(2)}% of 1 core)`);
console.log(`  Reference raw tanh loop: ${rawMs.toFixed(2)} ms`);
unitCpu.dispose();

// --- D4: HIGH 12kHz magnitude, slope, phase & symmetry vs analog & RBJ baseline ---
console.log('\n=== D4: HIGH 12 kHz +18 dB (DECRAMPED vs RBJ vs ANALOG) ===');
const measureToneMagPhase = (sr: number, f: number, fn: (x: number) => number) => {
  const nSkip = 1024;
  const nCycles = Math.max(12, Math.round(f * 4096 / sr));
  const nMeas = Math.max(1024, Math.round(nCycles * sr / f));
  const fEx = nCycles * sr / nMeas;
  const w = 2 * Math.PI * fEx / sr;
  const amp = 0.05;
  let re = 0, im = 0;
  for (let n = 0; n < nSkip + nMeas; n++) {
    const y = fn(amp * Math.sin(w * n));
    if (n >= nSkip) {
      const idx = n - nSkip;
      re += y * Math.sin(w * (n));
      im += y * Math.cos(w * (n));
    }
  }
  const mag = 2 * Math.hypot(re, im) / nMeas;
  const phaseDeg = Math.atan2(im, re) * 180 / Math.PI;
  return { magDb: db(mag / amp), phaseDeg };
};
const analogHS = (f: number) => {
  const A = Math.pow(10, 18 / 40), Q = 0.65, w = f / 12000;
  const numRe = A * (1 - A * w * w), numIm = A * (Math.sqrt(A) / Q) * w;
  const denRe = A - w * w, denIm = (Math.sqrt(A) / Q) * w;
  const dd = denRe * denRe + denIm * denIm;
  const re = (numRe * denRe + numIm * denIm) / dd;
  const im = (numIm * denRe - numRe * denIm) / dd;
  return { magDb: db(Math.hypot(re, im)), phaseDeg: Math.atan2(im, re) * 180 / Math.PI };
};
for (const sr of [44100, 48000, 96000]) {
  console.log(`\n-- sr=${sr} Hz --`);
  console.log('  freq  | analog |  RBJ   |  FIX   | errFix | symErr  | phAna | phFix | phRBJ');
  for (const f of [2000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]) {
    const eqB = new EqMtr642(sr); eqB.setBands(0, 0, 18, true);
    const eqC = new EqMtr642(sr); eqC.setBands(0, 0, -18, true);
    const rbj = new BiquadFilter(sr); rbj.setParameters('highshelf', 12000, 0.65, 18, true);
    const a = analogHS(f);
    const mB = measureToneMagPhase(sr, f, x => eqB.processSample(x));
    const mC = measureToneMagPhase(sr, f, x => eqC.processSample(x));
    const mR = measureToneMagPhase(sr, f, x => rbj.processSample(x));
    console.log(`  ${String(f).padStart(5)} | ${a.magDb.toFixed(3).padStart(6)} | ${mR.magDb.toFixed(3).padStart(6)} | ${mB.magDb.toFixed(3).padStart(6)} | ${(mB.magDb-a.magDb>=0?'+':'')+(mB.magDb-a.magDb).toFixed(3).padStart(5)} | ${(mB.magDb+mC.magDb).toExponential(1).padStart(7)} | ${a.phaseDeg.toFixed(1).padStart(5)} | ${mB.phaseDeg.toFixed(1).padStart(5)} | ${mR.phaseDeg.toFixed(1).padStart(5)}`);
  }
}

// EqMtr642 setBands timing (cache hit vs fresh LM solve)
const eqTime = new EqMtr642(48000);
const tEq0 = performance.now();
for (let g = -18; g <= 18; g += 0.5) eqTime.setBands(0, 0, g, false);
const tEqMs = performance.now() - tEq0;
console.log(`\nEqMtr642.setBands() 73 distinct HIGH gains: ${tEqMs.toFixed(2)} ms (${(tEqMs/73).toFixed(4)} ms/call)`);
