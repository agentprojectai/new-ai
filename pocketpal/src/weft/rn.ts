/**
 * React Native bindings for the WEFT runtime: random-access reads over
 * react-native-fs, cheap `weft` arch detection, and context loading.
 *
 * `RNFS.read(path, length, position, 'base64')` is the same primitive
 * ggufHeader.ts already uses for metadata probing, so this module adds
 * no new native surface.
 */

import * as RNFS from '@dr.pogodin/react-native-fs';
import {toByteArray} from 'base64-js';
import {loadWeftGguf, type ReadRange} from './gguf';
import {WeftContext} from './context';

/** Random-access reader over a local file (used by loadWeftGguf). */
export function fileReadRange(path: string): ReadRange {
  return async (offset, length) => {
    if (length <= 0) return new Uint8Array(0);
    const b64 = await RNFS.read(path, length, offset, 'base64');
    return toByteArray(b64);
  };
}

const GGUF_MAGIC = [0x47, 0x47, 0x55, 0x46]; // 'GGUF' LE

/**
 * True when the file is a WEFT GGUF (general.architecture = "weft").
 * Reads only the first 512 bytes: the exporter writes the arch KV
 * first, so a fixed structural check (key "general.architecture",
 * u32 value "weft") is exact and cheap. Any parse surprise falls back
 * to a substring scan of the same 512 bytes.
 */
export async function isWeftGguf(path: string): Promise<boolean> {
  try {
    const b64 = await RNFS.read(path, 512, 0, 'base64').catch(() => null);
    if (!b64) return false;
    const bytes = toByteArray(b64);
    if (bytes.length < 68) return false;
    for (let i = 0; i < 4; i++) {
      if (bytes[i] !== GGUF_MAGIC[i]) return false;
    }
    // layout: magic(4) version(4) nTensors(8) nKvs(8) | keylen(8) key type(4) vlen(8) value
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const keyLen = Number(dv.getBigUint64(24, true));
    if (keyLen === 20) {
      let key = '';
      for (let i = 32; i < 52; i++) key += String.fromCharCode(bytes[i]);
      if (key === 'general.architecture') {
        // KV type 8 = GGUF string; value = "weft" (4 bytes)
        const typ = dv.getUint32(52, true);
        const vLen = Number(dv.getBigUint64(56, true));
        if (typ === 8 && vLen === 4) {
          return (
            bytes[64] === 0x77 && // w e f t
            bytes[65] === 0x65 &&
            bytes[66] === 0x66 &&
            bytes[67] === 0x74
          );
        }
      }
    }
    // fallback: scan the head for the arch string
    let head = '';
    for (let i = 0; i < bytes.length; i++)
      head += String.fromCharCode(bytes[i]);
    return head.includes('weft');
  } catch {
    return false;
  }
}

/** Load a WEFT GGUF from disk and wrap it in a completion-ready context. */
export async function loadWeftContextFromPath(
  path: string,
): Promise<WeftContext> {
  const {lm, meta} = await loadWeftGguf(fileReadRange(path));
  const ctx = new WeftContext(path, lm, meta);
  return ctx;
}
