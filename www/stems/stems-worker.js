// DeckFlow DJ – AI stem separation worker (HTDemucs via ONNX Runtime Web)
importScripts('ort.webgpu.min.js');
ort.env.wasm.wasmPaths = self.location.href.replace(/[^/]*$/, '');
/**
 * Cooley-Tukey FFT algorithm
 */
function fft(realInput, imagInput = null) {
    const n = realInput.length;
    // Check if power of 2
    if ((n & (n - 1)) !== 0) {
        throw new Error('FFT size must be power of 2');
    }
    const real = new Float32Array(realInput);
    const imag = imagInput ? new Float32Array(imagInput) : new Float32Array(n);
    // Bit-reversal permutation
    let j = 0;
    for (let i = 0; i < n - 1; i++) {
        if (i < j) {
            [real[i], real[j]] = [real[j], real[i]];
            [imag[i], imag[j]] = [imag[j], imag[i]];
        }
        let k = n >> 1;
        while (k <= j) {
            j -= k;
            k >>= 1;
        }
        j += k;
    }
    // Cooley-Tukey decimation-in-time
    for (let len = 2; len <= n; len <<= 1) {
        const halfLen = len >> 1;
        const angle = (-2 * Math.PI) / len;
        for (let i = 0; i < n; i += len) {
            let wr = 1, wi = 0;
            for (let j = 0; j < halfLen; j++) {
                const k = i + j;
                const l = k + halfLen;
                const tr = wr * real[l] - wi * imag[l];
                const ti = wr * imag[l] + wi * real[l];
                real[l] = real[k] - tr;
                imag[l] = imag[k] - ti;
                real[k] += tr;
                imag[k] += ti;
                const wtemp = wr;
                wr = wtemp * Math.cos(angle) - wi * Math.sin(angle);
                wi = wtemp * Math.sin(angle) + wi * Math.cos(angle);
            }
        }
    }
    return { real, imag };
}
/**
 * Inverse FFT
 */
function ifft(realInput, imagInput) {
    const n = realInput.length;
    // IFFT = conj(FFT(conj(x))) / n
    // Conjugate input
    const imagConj = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        imagConj[i] = -imagInput[i];
    }
    // Forward FFT
    const result = fft(realInput, imagConj);
    // Conjugate and normalize output
    for (let i = 0; i < n; i++) {
        result.real[i] /= n;
        result.imag[i] = -result.imag[i] / n;
    }
    return result;
}
function hannWindow(n) {
    const window = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        window[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / n));
    }
    return window;
}
/**
 * Pad array with reflect mode
 * Matches PyTorch's F.pad with mode='reflect'
 */
function padReflect(arr, padLeft, padRight) {
    const length = arr.length;
    const newLength = length + padLeft + padRight;
    const result = new Float32Array(newLength);
    // Copy original data
    for (let i = 0; i < length; i++) {
        result[padLeft + i] = arr[i];
    }
    // Reflect left
    for (let i = 0; i < padLeft; i++) {
        const srcIdx = padLeft - i;
        result[i] = result[srcIdx];
    }
    // Reflect right
    for (let i = 0; i < padRight; i++) {
        const dstIdx = padLeft + length + i;
        const srcIdx = padLeft + length - 2 - i;
        result[dstIdx] = result[srcIdx];
    }
    return result;
}
/**
 * Pad1d - matches Python's pad1d function
 */
function pad1d(x, paddings, mode = 'constant') {
    const length = x.shape[x.shape.length - 1];
    const [paddingLeft, paddingRight] = paddings;
    let xData = x.data;
    let xShape = x.shape;
    let actualPaddingLeft = paddingLeft;
    let actualPaddingRight = paddingRight;
    // Handle reflect mode with small input
    if (mode === 'reflect') {
        const maxPad = Math.max(paddingLeft, paddingRight);
        if (length <= maxPad) {
            const extraPad = maxPad - length + 1;
            const extraPadRight = Math.min(paddingRight, extraPad);
            const extraPadLeft = extraPad - extraPadRight;
            // First pad with zeros
            const shape = [...xShape];
            shape[shape.length - 1] = length + extraPadLeft + extraPadRight;
            const totalSize = shape.reduce((a, b) => a * b, 1);
            const tempData = new Float32Array(totalSize);
            const outerSize = totalSize / shape[shape.length - 1];
            const newLength = shape[shape.length - 1];
            for (let i = 0; i < outerSize; i++) {
                for (let j = 0; j < length; j++) {
                    tempData[i * newLength + extraPadLeft + j] = xData[i * length + j];
                }
            }
            xData = tempData;
            xShape = shape;
            actualPaddingLeft = paddingLeft - extraPadLeft;
            actualPaddingRight = paddingRight - extraPadRight;
        }
    }
    const currentLength = xShape[xShape.length - 1];
    const shape = [...xShape];
    shape[shape.length - 1] = currentLength + actualPaddingLeft + actualPaddingRight;
    const totalSize = shape.reduce((a, b) => a * b, 1);
    const out = new Float32Array(totalSize);
    const outerSize = totalSize / shape[shape.length - 1];
    const outputLength = shape[shape.length - 1];
    for (let i = 0; i < outerSize; i++) {
        const srcOffset = i * currentLength;
        const dstOffset = i * outputLength;
        if (mode === 'constant') {
            // Copy data with zero padding
            for (let j = 0; j < currentLength; j++) {
                out[dstOffset + actualPaddingLeft + j] = xData[srcOffset + j];
            }
        }
        else if (mode === 'reflect') {
            // Extract slice for this outer dimension
            const slice = xData.slice(srcOffset, srcOffset + currentLength);
            const padded = padReflect(slice, actualPaddingLeft, actualPaddingRight);
            for (let j = 0; j < outputLength; j++) {
                out[dstOffset + j] = padded[j];
            }
        }
    }
    return { data: out, shape: shape };
}
/**
 * STFT - Short-Time Fourier Transform
 * Matches PyTorch's torch.stft behavior
 */
function stft(x, nFft, hopLength, window, normalized = true, center = true, padMode = 'reflect') {
    // x is {data, shape} where shape is [batch, length]
    const [batch, length] = x.shape;
    let inputData = x.data;
    let inputLength = length;
    // Center padding
    if (center) {
        const pad = Math.floor(nFft / 2);
        const padded = pad1d(x, [pad, pad], padMode);
        inputData = padded.data;
        inputLength = padded.shape[padded.shape.length - 1];
    }
    // Calculate number of frames
    const numFrames = Math.floor((inputLength - nFft) / hopLength) + 1;
    const numFreqs = Math.floor(nFft / 2) + 1;
    // Output: [batch, freqs, frames] complex
    const realOut = new Float32Array(batch * numFreqs * numFrames);
    const imagOut = new Float32Array(batch * numFreqs * numFrames);
    // Normalization factor
    const norm = normalized ? 1.0 / Math.sqrt(nFft) : 1.0;
    for (let b = 0; b < batch; b++) {
        for (let frame = 0; frame < numFrames; frame++) {
            const frameStart = frame * hopLength;
            // Apply window and prepare for FFT
            const frameData = new Float32Array(nFft);
            for (let i = 0; i < nFft; i++) {
                const idx = b * inputLength + frameStart + i;
                frameData[i] = inputData[idx] * window[i] * norm;
            }
            // Compute FFT
            const { real, imag } = fft(frameData);
            // Store only positive frequencies (up to Nyquist)
            for (let freq = 0; freq < numFreqs; freq++) {
                const outIdx = b * numFreqs * numFrames + freq * numFrames + frame;
                realOut[outIdx] = real[freq];
                imagOut[outIdx] = imag[freq];
            }
        }
    }
    return {
        real: { data: realOut, shape: [batch, numFreqs, numFrames] },
        imag: { data: imagOut, shape: [batch, numFreqs, numFrames] },
    };
}
function spectro(x, nFft = 512, hopLength = null) {
    if (hopLength === null) {
        hopLength = Math.floor(nFft / 4);
    }
    // x has shape [..., length]
    const originalShape = x.shape;
    const length = originalShape[originalShape.length - 1];
    // Reshape to [batch, length]
    const otherSize = x.data.length / length;
    const reshapedX = {
        data: x.data,
        shape: [otherSize, length],
    };
    const window = hannWindow(nFft);
    const result = stft(reshapedX, nFft, hopLength, window, true, true, 'reflect');
    // Reshape back to [..., freqs, frames]
    const [batch, freqs, frames] = result.real.shape;
    const outputShape = [...originalShape.slice(0, -1), freqs, frames];
    return {
        real: { data: result.real.data, shape: outputShape },
        imag: { data: result.imag.data, shape: outputShape },
    };
}
function spec(x) {
    const hl = 1024;
    // le = ceil(x.shape[-1] / hl)
    const lastDimLength = x.shape[x.shape.length - 1];
    const le = Math.ceil(lastDimLength / hl);
    // pad = hl // 2 * 3
    const pad = Math.floor(hl / 2) * 3;
    // Pad input
    const paddingRight = pad + le * hl - lastDimLength;
    const paddedX = pad1d(x, [pad, paddingRight], 'reflect');
    // Compute spectrogram
    const z = spectro(paddedX, 4096, hl);
    // z[..., :-1, :] - remove last frequency bin
    const zShape = z.real.shape;
    const newFreqs = zShape[zShape.length - 2] - 1;
    const frames = zShape[zShape.length - 1];
    const outerSize = z.real.data.length / (zShape[zShape.length - 2] * frames);
    const newShape = [...zShape];
    newShape[newShape.length - 2] = newFreqs;
    const newSize = newShape.reduce((a, b) => a * b, 1);
    const newReal = new Float32Array(newSize);
    const newImag = new Float32Array(newSize);
    for (let i = 0; i < outerSize; i++) {
        for (let freq = 0; freq < newFreqs; freq++) {
            for (let frame = 0; frame < frames; frame++) {
                const oldIdx = i * zShape[zShape.length - 2] * frames + freq * frames + frame;
                const newIdx = i * newFreqs * frames + freq * frames + frame;
                newReal[newIdx] = z.real.data[oldIdx];
                newImag[newIdx] = z.imag.data[oldIdx];
            }
        }
    }
    // z[..., 2:2+le] - slice frames
    const slicedShape = [...newShape];
    slicedShape[slicedShape.length - 1] = le;
    const slicedSize = slicedShape.reduce((a, b) => a * b, 1);
    const slicedReal = new Float32Array(slicedSize);
    const slicedImag = new Float32Array(slicedSize);
    for (let i = 0; i < outerSize; i++) {
        for (let freq = 0; freq < newFreqs; freq++) {
            for (let frame = 0; frame < le; frame++) {
                const srcIdx = i * newFreqs * frames + freq * frames + (2 + frame);
                const dstIdx = i * newFreqs * le + freq * le + frame;
                slicedReal[dstIdx] = newReal[srcIdx];
                slicedImag[dstIdx] = newImag[srcIdx];
            }
        }
    }
    return {
        real: { data: slicedReal, shape: slicedShape },
        imag: { data: slicedImag, shape: slicedShape },
    };
}
function magnitude(z) {
    // z is complex with shape [B, C, Fr, T]
    const [B, C, Fr, T] = z.real.shape;
    // view_as_real adds a dimension of size 2 at the end: [B, C, Fr, T, 2]
    // permute(0, 1, 4, 2, 3) -> [B, C, 2, Fr, T]
    // reshape to [B, C*2, Fr, T]
    const outShape = [B, C * 2, Fr, T];
    const outSize = B * C * 2 * Fr * T;
    const out = new Float32Array(outSize);
    for (let b = 0; b < B; b++) {
        for (let c = 0; c < C; c++) {
            for (let fr = 0; fr < Fr; fr++) {
                for (let t = 0; t < T; t++) {
                    const srcIdx = b * C * Fr * T + c * Fr * T + fr * T + t;
                    // Real part goes to channel c*2
                    const dstIdxReal = b * (C * 2) * Fr * T + c * 2 * Fr * T + fr * T + t;
                    out[dstIdxReal] = z.real.data[srcIdx];
                    // Imag part goes to channel c*2+1
                    const dstIdxImag = b * (C * 2) * Fr * T + (c * 2 + 1) * Fr * T + fr * T + t;
                    out[dstIdxImag] = z.imag.data[srcIdx];
                }
            }
        }
    }
    return { data: out, shape: outShape };
}
/**
 * ISTFT - Inverse Short-Time Fourier Transform
 * Matches PyTorch's torch.istft behavior
 */
function istft(z, nFft, hopLength, window, normalized = true, length = null, center = true) {
    // z is complex with shape [batch, freqs, frames]
    const [batch, freqs, numFrames] = z.real.shape;
    if (2 * freqs - 2 !== nFft) {
        throw new Error(`Expected freqs = nFft/2 + 1, got freqs=${freqs}, nFft=${nFft}`);
    }
    // Calculate output length
    let outputLength;
    if (length !== null) {
        outputLength = length;
    }
    else {
        outputLength = nFft + (numFrames - 1) * hopLength;
    }
    // Account for center padding
    if (center) {
        outputLength -= nFft;
    }
    // Initialize output
    const output = new Float32Array(batch * outputLength);
    const windowSum = new Float32Array(batch * outputLength);
    // Normalization factor
    const norm = normalized ? Math.sqrt(nFft) : 1.0;
    for (let b = 0; b < batch; b++) {
        for (let frame = 0; frame < numFrames; frame++) {
            // Reconstruct full FFT spectrum (including negative frequencies)
            const fullReal = new Float32Array(nFft);
            const fullImag = new Float32Array(nFft);
            // Positive frequencies (0 to Nyquist)
            for (let freq = 0; freq < freqs; freq++) {
                const idx = b * freqs * numFrames + freq * numFrames + frame;
                fullReal[freq] = z.real.data[idx];
                fullImag[freq] = z.imag.data[idx];
            }
            // Negative frequencies (conjugate symmetry)
            for (let freq = freqs; freq < nFft; freq++) {
                const mirrorFreq = nFft - freq;
                fullReal[freq] = fullReal[mirrorFreq];
                fullImag[freq] = -fullImag[mirrorFreq];
            }
            // Inverse FFT
            const frameData = ifft(fullReal, fullImag);
            // Apply window and overlap-add
            const frameStart = frame * hopLength - (center ? nFft / 2 : 0);
            for (let i = 0; i < nFft; i++) {
                const outputIdx = frameStart + i;
                if (outputIdx >= 0 && outputIdx < outputLength) {
                    const globalIdx = b * outputLength + outputIdx;
                    output[globalIdx] += frameData.real[i] * window[i] * norm;
                    windowSum[globalIdx] += window[i] * window[i];
                }
            }
        }
    }
    // Normalize by window sum
    for (let i = 0; i < output.length; i++) {
        if (windowSum[i] > 1e-8) {
            output[i] /= windowSum[i];
        }
    }
    return {
        data: output,
        shape: [batch, outputLength],
    };
}
function ispectro(z, hopLength = null, length = null) {
    // z has shape [..., freqs, frames] with real and imag
    const originalShape = z.real.shape;
    const freqs = originalShape[originalShape.length - 2];
    const frames = originalShape[originalShape.length - 1];
    const nFft = 2 * freqs - 2;
    if (hopLength === null) {
        hopLength = Math.floor(nFft / 4);
    }
    // Reshape to [batch, freqs, frames]
    const otherSize = z.real.data.length / (freqs * frames);
    const reshapedZ = {
        real: { data: z.real.data, shape: [otherSize, freqs, frames] },
        imag: { data: z.imag.data, shape: [otherSize, freqs, frames] },
    };
    const window = hannWindow(nFft);
    const result = istft(reshapedZ, nFft, hopLength, window, true, length, true);
    // Reshape back to [..., length]
    const outputLength = result.shape[1];
    const outputShape = [...originalShape.slice(0, -2), outputLength];
    return {
        data: result.data,
        shape: outputShape,
    };
}
/**
 * Pad complex tensor on frequency or time dimensions
 */
function padComplex(z, padFreq, padTime) {
    const shape = z.real.shape;
    const ndim = shape.length;
    // padFreq is [left, right] for second-to-last dimension
    // padTime is [left, right] for last dimension
    const [padFreqLeft, padFreqRight] = padFreq;
    const [padTimeLeft, padTimeRight] = padTime;
    const oldFreqs = shape[ndim - 2];
    const oldFrames = shape[ndim - 1];
    const newFreqs = oldFreqs + padFreqLeft + padFreqRight;
    const newFrames = oldFrames + padTimeLeft + padTimeRight;
    const newShape = [...shape];
    newShape[ndim - 2] = newFreqs;
    newShape[ndim - 1] = newFrames;
    const totalSize = newShape.reduce((a, b) => a * b, 1);
    const newReal = new Float32Array(totalSize);
    const newImag = new Float32Array(totalSize);
    const outerSize = totalSize / (newFreqs * newFrames);
    for (let i = 0; i < outerSize; i++) {
        for (let freq = 0; freq < oldFreqs; freq++) {
            for (let frame = 0; frame < oldFrames; frame++) {
                const oldIdx = i * oldFreqs * oldFrames + freq * oldFrames + frame;
                const newIdx = i * newFreqs * newFrames + (freq + padFreqLeft) * newFrames + (frame + padTimeLeft);
                newReal[newIdx] = z.real.data[oldIdx];
                newImag[newIdx] = z.imag.data[oldIdx];
            }
        }
    }
    return {
        real: { data: newReal, shape: newShape },
        imag: { data: newImag, shape: newShape },
    };
}
function ispec(z, length) {
    const hl = 1024;
    // z = F.pad(z, (0, 0, 0, 1)) - pad frequency dimension by 1 on the right
    let paddedZ = padComplex(z, [0, 1], [0, 0]);
    // z = F.pad(z, (2, 2)) - pad time dimension by 2 on each side
    paddedZ = padComplex(paddedZ, [0, 0], [2, 2]);
    // Compute parameters
    const pad = Math.floor(hl / 2) * 3;
    const le = hl * Math.ceil(length / hl) + 2 * pad;
    // Inverse spectrogram
    const x = ispectro(paddedZ, hl, le);
    // Crop to desired length: x[..., pad: pad + length]
    const shape = x.shape;
    const lastDim = shape.length - 1;
    const totalLength = shape[lastDim];
    const newShape = [...shape];
    newShape[lastDim] = length;
    const totalSize = newShape.reduce((a, b) => a * b, 1);
    const newData = new Float32Array(totalSize);
    const outerSize = totalSize / length;
    for (let i = 0; i < outerSize; i++) {
        for (let j = 0; j < length; j++) {
            const oldIdx = i * totalLength + pad + j;
            const newIdx = i * length + j;
            newData[newIdx] = x.data[oldIdx];
        }
    }
    return { data: newData, shape: newShape };
}

// ===== DeckFlow stems: HTDemucs separation with low-memory streaming overlap-add =====
const STEMS = { session: null, inNames: null, outNames: null, ep: '' };
async function stemsInit(modelUrl, threads, preferGpu) {
  ort.env.wasm.numThreads = threads || 1;
  const tries = preferGpu && self.navigator && self.navigator.gpu ? [['webgpu'], ['wasm']] : [['wasm']];
  let lastErr;
  for (const eps of tries) {
    try { STEMS.session = await ort.InferenceSession.create(modelUrl, { executionProviders: eps, graphOptimizationLevel: 'all' }); STEMS.ep = eps[0]; break; }
    catch (e) { lastErr = e; }
  }
  if (!STEMS.session) throw lastErr;
  STEMS.inNames = STEMS.session.inputNames; STEMS.outNames = STEMS.session.outputNames;
  return STEMS.ep;
}
function resampleF(x, from, to) {
  if (from === to) return x;
  const n = Math.floor(x.length * to / from), y = new Float32Array(n), k = from / to;
  for (let i = 0; i < n; i++) { const p = i * k, j = Math.floor(p), f = p - j; const a = x[j] || 0, b = x[j + 1] || 0; y[i] = a + (b - a) * f; }
  return y;
}
function resampleI16(x, from, to, n) {
  if (from === to) return x;
  const y = new Int16Array(n), k = from / to;
  for (let i = 0; i < n; i++) { const p = i * k, j = Math.floor(p), f = p - j; const a = x[j] || 0, b = x[j + 1] || 0; y[i] = a + (b - a) * f; }
  return y;
}
async function stemsRun(L, R, sr, progress) {
  const S = 44100, l = resampleF(L, sr, S), r = resampleF(R, sr, S), n = l.length;
  const seg = Math.floor(7.8 * S), stride = Math.floor(0.75 * seg);
  const w = new Float32Array(seg);
  for (let i = 0; i < Math.floor(seg / 2) + 1; i++) w[i] = i + 1;
  for (let i = Math.floor(seg / 2) + 1; i < seg; i++) w[i] = seg - i;
  let mw = 0; for (let i = 0; i < seg; i++) mw = Math.max(mw, w[i]); for (let i = 0; i < seg; i++) w[i] /= mw;
  // ring accumulators: vocals L/R, drums L/R, weights
  const ring = [0, 1, 2, 3].map(() => new Float32Array(seg)), rw = new Float32Array(seg);
  const out = [0, 1, 2, 3].map(() => new Int16Array(n)); // vL vR dL dR
  let fin = 0;
  const flush = (upto) => {
    for (; fin < upto; fin++) {
      const k = fin % seg, sw = rw[k] || 1;
      for (let q = 0; q < 4; q++) { let v = ring[q][k] / sw; v = v > 1 ? 1 : v < -1 ? -1 : v; out[q][fin] = Math.round(v * 32767); ring[q][k] = 0; }
      rw[k] = 0;
    }
  };
  const total = Math.ceil(n / stride);
  let idx = 0;
  for (let offset = 0; offset < n; offset += stride) {
    const len = Math.min(seg, n - offset), delta = seg - len, start = offset - Math.floor(delta / 2);
    const mix = new Float32Array(2 * seg);
    for (let j = 0; j < seg; j++) { const s = start + j; if (s >= 0 && s < n) { mix[j] = l[s]; mix[seg + j] = r[s]; } }
    const mixT = { data: mix, shape: [1, 2, seg] };
    const z = spec(mixT), mag = magnitude(z);
    const feeds = {};
    feeds[STEMS.inNames[0]] = new ort.Tensor('float32', mix, [1, 2, seg]);
    feeds[STEMS.inNames[1]] = new ort.Tensor('float32', mag.data, mag.shape);
    const res = await STEMS.session.run(feeds);
    const oX = res[STEMS.outNames[0]], oXt = res[STEMS.outNames[1]];
    const zout = maskC({ data: oX.data, shape: oX.dims });
    const tfs = ispec(zout, seg); // [1,4,2,seg]
    const T = oXt.dims[oXt.dims.length - 1], a = oXt.data, b = tfs.data, tl = tfs.shape[tfs.shape.length - 1];
    // sum branches, crop to seg, center-trim to len
    const c0 = Math.floor((seg - len) / 2);
    for (const [q, s, c] of [[0, 3, 0], [1, 3, 1], [2, 0, 0], [3, 0, 1]]) {
      const baseA = (s * 2 + c) * T, baseB = (s * 2 + c) * tl, rq = ring[q];
      for (let t = 0; t < len; t++) { const tt = c0 + t; rq[(offset + t) % seg] += w[t] * (a[baseA + tt] + b[baseB + tt]); }
    }
    for (let t = 0; t < len; t++) rw[(offset + t) % seg] += w[t];
    idx++;
    flush(offset + stride >= n ? n : Math.min(n, offset + stride));
    progress && progress(idx, total);
  }
  flush(n);
  const m = Math.floor(L.length);
  return out.map(x => resampleI16(x, S, sr, m));
}
function maskC(m) {
  const [B, S, C, Fr, T] = m.shape, Ch = C / 2, sz = B * S * Ch * Fr * T, re = new Float32Array(sz), im = new Float32Array(sz), FT = Fr * T;
  for (let s = 0; s < S; s++) for (let c = 0; c < Ch; c++) {
    const src = (s * C + c * 2) * FT, dst = (s * Ch + c) * FT;
    re.set(m.data.subarray(src, src + FT), dst); im.set(m.data.subarray(src + FT, src + 2 * FT), dst);
  }
  const shape = [B, S, Ch, Fr, T];
  return { real: { data: re, shape }, imag: { data: im, shape } };
}
let ready = null;
self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.t === 'init') {
      if (!ready) ready = stemsInit(new URL('htdemucs.onnx', self.location.href).href, m.threads, m.gpu);
      const ep = await ready; self.postMessage({ t: 'ready', ep, threads: ort.env.wasm.numThreads });
    } else if (m.t === 'run') {
      await ready;
      const t0 = Date.now();
      const out = await stemsRun(m.L, m.R, 44100, (a, b) => self.postMessage({ t: 'prog', id: m.id, a, b, el: (Date.now() - t0) / 1000 }));
      // to deck sample rate
      const n = Math.round(m.L.length * m.sr / 44100);
      const res = m.sr === 44100 ? out : out.map(x => resampleI16(x, 44100, m.sr, n));
      self.postMessage({ t: 'done', id: m.id, sr: m.sr, VL: res[0], VR: res[1], DL: res[2], DR: res[3], el: (Date.now() - t0) / 1000 }, res.map(x => x.buffer));
    }
  } catch (err) { self.postMessage({ t: 'err', id: m.id, err: String(err && err.message || err) }); }
};
