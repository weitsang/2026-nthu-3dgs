/* WebGL2 Gaussian splat viewer for the deck.
   Renderer adapted from docs/javascripts/unit14-apps.js (CP4282 notes). Additions:
   - a footprint multiplier k that scales every 3D covariance by k^2 (Lego slide);
   - a "centers" mode that draws each Gaussian's centre as a fixed-size opaque dot (Playroom slide);
   - two input formats: the Unit 14 20-byte records and the standard 32-byte .splat records;
   - an orbit camera around an arbitrary up axis, optionally starting at a training camera.
   Models are embedded as base64 in assets/*.js so the deck also works when opened from file://. */
(() => {
  'use strict';

  const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

  // Fill one 16-float record: centre, opacity, upper triangle of the covariance, colour.
  function packRecord(data, i, px, py, pz, s0, s1, s2, w, x, y, z, r, g, b, a) {
    const qn = Math.hypot(w, x, y, z) || 1; w /= qn; x /= qn; y /= qn; z /= qn;
    const R00 = 1 - 2 * (y * y + z * z), R01 = 2 * (x * y - w * z), R02 = 2 * (x * z + w * y);
    const R10 = 2 * (x * y + w * z), R11 = 1 - 2 * (x * x + z * z), R12 = 2 * (y * z - w * x);
    const R20 = 2 * (x * z - w * y), R21 = 2 * (y * z + w * x), R22 = 1 - 2 * (x * x + y * y);
    const M00 = R00 * s0, M01 = R01 * s1, M02 = R02 * s2;
    const M10 = R10 * s0, M11 = R11 * s1, M12 = R12 * s2;
    const M20 = R20 * s0, M21 = R21 * s1, M22 = R22 * s2;
    const o = 16 * i;
    data[o] = px; data[o + 1] = py; data[o + 2] = pz; data[o + 3] = 0;
    data[o + 4] = M00 * M00 + M01 * M01 + M02 * M02;
    data[o + 5] = M00 * M10 + M01 * M11 + M02 * M12;
    data[o + 6] = M00 * M20 + M01 * M21 + M02 * M22;
    data[o + 7] = a;
    data[o + 8] = M10 * M10 + M11 * M11 + M12 * M12;
    data[o + 9] = M10 * M20 + M11 * M21 + M12 * M22;
    data[o + 10] = M20 * M20 + M21 * M21 + M22 * M22;
    data[o + 11] = 0;
    data[o + 12] = r; data[o + 13] = g; data[o + 14] = b; data[o + 15] = 0;
  }

  // Unit 14 records: 80-byte header, then 20 bytes per splat (quantized).
  function decodeLego(buffer) {
    const view = new DataView(buffer);
    const n = view.getUint32(4, true);
    const f = (i) => view.getFloat32(8 + 4 * i, true);
    const lo = [f(0), f(1), f(2)], hi = [f(3), f(4), f(5)], sLo = f(6), sHi = f(7);
    const rows = Math.ceil((4 * n) / 4096);
    const data = new Float32Array(4096 * rows * 4);
    const centres = new Float32Array(3 * n);
    const bytes = new Uint8Array(buffer, 80);
    const ds = (sHi - sLo) / 255;
    for (let i = 0; i < n; i++) {
      const o = 20 * i;
      const px = lo[0] + ((bytes[o] | (bytes[o + 1] << 8)) / 65535) * (hi[0] - lo[0]);
      const py = lo[1] + ((bytes[o + 2] | (bytes[o + 3] << 8)) / 65535) * (hi[1] - lo[1]);
      const pz = lo[2] + ((bytes[o + 4] | (bytes[o + 5] << 8)) / 65535) * (hi[2] - lo[2]);
      packRecord(data, i, px, py, pz,
        Math.exp(sLo + bytes[o + 6] * ds), Math.exp(sLo + bytes[o + 7] * ds), Math.exp(sLo + bytes[o + 8] * ds),
        bytes[o + 14] / 127.5 - 1, bytes[o + 15] / 127.5 - 1, bytes[o + 16] / 127.5 - 1, bytes[o + 17] / 127.5 - 1,
        bytes[o + 10] / 255, bytes[o + 11] / 255, bytes[o + 12] / 255, bytes[o + 13] / 255);
      centres[3 * i] = px; centres[3 * i + 1] = py; centres[3 * i + 2] = pz;
    }
    return { n, rows, data, centres };
  }

  // Standard .splat: 32 bytes per splat = position f32x3, scale f32x3, RGBA u8x4, quaternion u8x4 (w,x,y,z).
  function decodeSplat32(buffer) {
    const n = Math.floor(buffer.byteLength / 32);
    const f32 = new Float32Array(buffer, 0, n * 8);
    const u8 = new Uint8Array(buffer);
    const rows = Math.ceil((4 * n) / 4096);
    const data = new Float32Array(4096 * rows * 4);
    const centres = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      const f = 8 * i, b = 32 * i;
      const px = f32[f], py = f32[f + 1], pz = f32[f + 2];
      packRecord(data, i, px, py, pz, f32[f + 3], f32[f + 4], f32[f + 5],
        (u8[b + 28] - 128) / 128, (u8[b + 29] - 128) / 128, (u8[b + 30] - 128) / 128, (u8[b + 31] - 128) / 128,
        u8[b + 24] / 255, u8[b + 25] / 255, u8[b + 26] / 255, u8[b + 27] / 255);
      centres[3 * i] = px; centres[3 * i + 1] = py; centres[3 * i + 2] = pz;
    }
    return { n, rows, data, centres };
  }

  function splatViewer(canvas, opts) {
    const gl = canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: true });
    if (!gl) return null;
    const vs = `#version 300 es
      precision highp float; precision highp int;
      uniform highp sampler2D u_data;
      uniform mat3 u_rot; uniform vec3 u_eye; uniform float u_focal; uniform vec2 u_size;
      uniform float u_k2; uniform float u_dot; uniform float u_dpr;
      in vec2 a_quad; in uint a_index;
      out vec4 v_colour; out vec2 v_pos;
      vec4 texel(int t) { return texelFetch(u_data, ivec2(t & 4095, t >> 12), 0); }
      void main() {
        int base = int(a_index) * 4;
        vec4 t0 = texel(base), t1 = texel(base + 1), t2 = texel(base + 2), t3 = texel(base + 3);
        vec3 cam = u_rot * (t0.xyz - u_eye);
        float z = cam.z;
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        if (z < 0.05) return;
        vec2 centre = u_focal * cam.xy / z;
        if (any(greaterThan(abs(centre), 1.3 * u_size))) return;
        vec2 major, minor;
        if (u_dot > 0.5) {
          // Centres mode: a fixed-size dot, independent of shape and opacity.
          major = vec2(0.6 * u_dpr, 0.0); minor = vec2(0.0, 0.6 * u_dpr);
        } else {
          mat3 S = u_k2 * mat3(t1.x, t1.y, t1.z, t1.y, t2.x, t2.y, t1.z, t2.y, t2.z);
          vec3 ru = (u_focal / z) * vec3(u_rot[0][0], u_rot[1][0], u_rot[2][0])
                  - (u_focal * cam.x / (z * z)) * vec3(u_rot[0][2], u_rot[1][2], u_rot[2][2]);
          vec3 rv = (u_focal / z) * vec3(u_rot[0][1], u_rot[1][1], u_rot[2][1])
                  - (u_focal * cam.y / (z * z)) * vec3(u_rot[0][2], u_rot[1][2], u_rot[2][2]);
          float a = dot(ru, S * ru) + 0.3, b = dot(ru, S * rv), c = dot(rv, S * rv) + 0.3;
          float mid = 0.5 * (a + c), rad = length(vec2(0.5 * (a - c), b));
          float l1 = mid + rad, l2 = max(mid - rad, 0.0);
          vec2 axis = abs(b) > 1e-12 ? normalize(vec2(b, l1 - a)) : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
          major = min(sqrt(2.0 * l1), 1024.0) * axis;
          minor = min(sqrt(2.0 * l2), 1024.0) * vec2(-axis.y, axis.x);
        }
        vec2 pixel = centre + a_quad.x * major + a_quad.y * minor;
        gl_Position = vec4(pixel.x / u_size.x, -pixel.y / u_size.y, 0.0, 1.0);
        v_colour = vec4(t3.rgb, u_dot > 0.5 ? 1.0 : t1.w);
        v_pos = a_quad;
      }`;
    const fs = `#version 300 es
      precision highp float;
      uniform float u_dot;
      in vec4 v_colour; in vec2 v_pos; out vec4 colour;
      void main() {
        float r2 = dot(v_pos, v_pos);
        if (u_dot > 0.5) { if (r2 > 4.0) discard; colour = vec4(v_colour.rgb, 1.0); return; }
        if (r2 > 4.0) discard;
        float alpha = min(0.99, exp(-r2) * v_colour.a);
        if (alpha < 1.0 / 255.0) discard;
        colour = vec4(v_colour.rgb * alpha, alpha);
      }`;
    function compile(type, src) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    const loc = (n) => gl.getUniformLocation(prog, n);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-2, -2, 2, -2, 2, 2, -2, 2]), gl.STATIC_DRAW);
    const aQuad = gl.getAttribLocation(prog, 'a_quad');
    gl.enableVertexAttribArray(aQuad);
    gl.vertexAttribPointer(aQuad, 2, gl.FLOAT, false, 0, 0);
    const indexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, indexBuffer);
    const aIndex = gl.getAttribLocation(prog, 'a_index');
    gl.enableVertexAttribArray(aIndex);
    gl.vertexAttribIPointer(aIndex, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(aIndex, 1);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.uniform1i(loc('u_data'), 0);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    // Orbit camera about `target`, with elevation measured from the `up` axis.
    const up = norm(opts.up || [0, 0, 1]);
    const ref = Math.abs(up[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    const e1 = norm([0, 1, 2].map((j) => ref[j] - dot(ref, up) * up[j]));
    const e2 = cross(up, e1);
    const home = { target: (opts.target || [0, 0, 0]).slice(), az: opts.az ?? -0.7, el: opts.el ?? 0.45, dist: opts.dist ?? 3.6 };
    if (opts.eye) {
      // Start at a given eye position looking at the target.
      const d = [opts.eye[0] - home.target[0], opts.eye[1] - home.target[1], opts.eye[2] - home.target[2]];
      home.dist = Math.hypot(d[0], d[1], d[2]);
      home.el = Math.asin(Math.max(-1, Math.min(1, dot(d, up) / home.dist)));
      home.az = Math.atan2(dot(d, e2), dot(d, e1));
    }
    const cam = { ...home, target: home.target.slice() };
    // minDist / 3: the camera can zoom in 3x closer than each viewer's configured limit.
    const minDist = (opts.minDist ?? 1.2) / 3, maxDist = opts.maxDist ?? 9;
    const fovY = opts.fovY ?? 0.6911;

    let model = null, frame = 0, k = 1, dotMode = 0, spin = !!opts.spin, last = 0, active = true;
    let order = null, depthKeys = null, depth = null, first = 0, count = 0;
    function basis() {
      const c = Math.cos(cam.el), s = Math.sin(cam.el), ca = Math.cos(cam.az), sa = Math.sin(cam.az);
      const dir = [0, 1, 2].map((j) => c * ca * e1[j] + c * sa * e2[j] + s * up[j]);
      const eye = [0, 1, 2].map((j) => cam.target[j] + cam.dist * dir[j]);
      const fwd = dir.map((v) => -v);
      const right = norm(cross(fwd, up));
      const down = cross(fwd, right);
      return { eye, right, down, fwd };
    }
    // Counting sort on 16-bit keys of log depth, farthest splat first; splats behind the camera go first.
    // Only splats first .. first + count - 1 are drawn (a layer of the model).
    function sort(b) {
      const { centres } = model;
      const n = count, end = first + count;
      let zmin = Infinity, zmax = -Infinity;
      for (let i = first; i < end; i++) {
        const d = (centres[3 * i] - b.eye[0]) * b.fwd[0] + (centres[3 * i + 1] - b.eye[1]) * b.fwd[1] +
          (centres[3 * i + 2] - b.eye[2]) * b.fwd[2];
        const ld = d > 0.05 ? Math.log(d) : -3;
        depth[i] = ld; if (ld < zmin) zmin = ld; if (ld > zmax) zmax = ld;
      }
      const scale = 65535 / Math.max(zmax - zmin, 1e-6);
      const counts = new Uint32Array(65536);
      for (let i = first; i < end; i++) { depthKeys[i] = 65535 - ((depth[i] - zmin) * scale) | 0; counts[depthKeys[i]]++; }
      for (let j = 1; j < 65536; j++) counts[j] += counts[j - 1];
      for (let i = end - 1; i >= first; i--) order[--counts[depthKeys[i]]] = i;
      gl.bindBuffer(gl.ARRAY_BUFFER, indexBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, order.subarray(0, n), gl.DYNAMIC_DRAW);
      return n;
    }
    // Keyboard flight: W/S forward/back along the view, A/D left/right, Q/E down/up along the scene's up axis.
    // Moves the orbit target (and so the eye with it) at a speed proportional to the orbit distance.
    const held = new Set();
    let lastMove = 0;
    function step(keys, dt) {
      const b = basis(), v = 0.8 * cam.dist * dt;
      const f = keys.has('w') - keys.has('s'), r = keys.has('d') - keys.has('a'), u = keys.has('e') - keys.has('q');
      for (let j = 0; j < 3; j++) cam.target[j] += v * (f * b.fwd[j] + r * b.right[j] + u * up[j]);
    }
    function move(t) {
      if (!held.size) { lastMove = 0; return; }
      if (lastMove) step(held, Math.min(t - lastMove, 50) / 1000);
      lastMove = t;
      request();
    }
    function render(t) {
      frame = 0;
      move(t);
      if (!model) return;
      if (spin && active) {
        if (last) cam.az += Math.min(t - last, 50) * 0.00015;
        last = t;
        request();
      }
      const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (!w || !h) return;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
      }
      const W = canvas.width, H = canvas.height;
      const focal = (0.5 * H) / Math.tan(0.5 * fovY);
      const b = basis();
      const drawn = sort(b);
      gl.viewport(0, 0, W, H);
      const bg = opts.background || [1, 1, 1];
      gl.clearColor(bg[0], bg[1], bg[2], 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniformMatrix3fv(loc('u_rot'), false, [b.right[0], b.down[0], b.fwd[0], b.right[1], b.down[1], b.fwd[1], b.right[2], b.down[2], b.fwd[2]]);
      gl.uniform3fv(loc('u_eye'), b.eye);
      gl.uniform1f(loc('u_focal'), focal);
      gl.uniform2f(loc('u_size'), W / 2, H / 2);
      gl.uniform1f(loc('u_k2'), k * k);
      gl.uniform1f(loc('u_dot'), dotMode);
      gl.uniform1f(loc('u_dpr'), dpr);
      gl.bindVertexArray(vao);
      gl.drawArraysInstanced(gl.TRIANGLE_FAN, 0, 4, drawn);
    }
    const request = () => { if (!frame) frame = requestAnimationFrame(render); };
    const pointers = new Map();
    let pinch = 0;
    canvas.addEventListener('pointerdown', (e) => {
      spin = false; last = 0;
      canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, [e.clientX, e.clientY]);
    });
    const release = (e) => { pointers.delete(e.pointerId); pinch = 0; };
    canvas.addEventListener('pointerup', release);
    canvas.addEventListener('pointercancel', release);
    canvas.addEventListener('pointermove', (e) => {
      if (!pointers.has(e.pointerId)) return;
      const [px, py] = pointers.get(e.pointerId);
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      if (pointers.size === 1) {
        cam.az -= (e.clientX - px) * 0.006;
        cam.el = Math.max(-1.4, Math.min(1.4, cam.el + (e.clientY - py) * 0.006));
      } else if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (pinch) cam.dist = Math.max(minDist, Math.min(maxDist, cam.dist * (pinch / d)));
        pinch = d;
      }
      request();
    });
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      cam.dist = Math.max(minDist, Math.min(maxDist, cam.dist * Math.exp(e.deltaY * 0.003)));
      request();
    }, { passive: false });
    const reset = () => { Object.assign(cam, { ...home, target: home.target.slice() }); request(); };
    canvas.addEventListener('dblclick', reset);
    // Keys act only while this viewer's slide is on screen; they are taken in the capture phase so
    // reveal.js does not also act on them (e.g. S for speaker notes).
    const onScreen = () => canvas.offsetParent !== null && !!canvas.closest('section.present');
    window.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || !onScreen()) return;
      if (e.target instanceof HTMLElement && e.target.matches('input, textarea, select, [contenteditable]')) return;
      const key = e.key.toLowerCase();
      if ('qweasd'.includes(key) && key.length === 1) {
        spin = false;
        // A tap nudges by 1/20 s worth of motion even if it is released before the next frame.
        if (!held.has(key)) { held.add(key); step(new Set([key]), 0.05); request(); }
      } else if (key === '0') {
        spin = false; held.clear(); reset();
      } else return;
      e.preventDefault(); e.stopImmediatePropagation();
    }, true);
    window.addEventListener('keyup', (e) => { if (held.delete(e.key.toLowerCase())) e.stopImmediatePropagation(); }, true);
    window.addEventListener('blur', () => held.clear());
    new ResizeObserver(request).observe(canvas);
    return {
      request,
      setModel(m) {
        model = m; first = 0; count = m.n;
        order = new Uint32Array(m.n); depthKeys = new Uint32Array(m.n); depth = new Float32Array(m.n);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 4096, m.rows, 0, gl.RGBA, gl.FLOAT, m.data);
        m.data = null; // the GPU copy is all the renderer needs
        request();
      },
      setFootprint(v) { k = v; request(); },
      setRange(f, c) { if (!model) return; first = f; count = Math.min(c, model.n - f); request(); },
      setCentres(on) { dotMode = on ? 1 : 0; request(); },
      setActive(on) { active = on; last = 0; request(); },
    };
  }

  function base64ToBuffer(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
  }
  // Load an embedded model script (assets/*.js sets a global) on demand; works from file://.
  // A model split into parts (for hosts with a per-file size cap) names its next part in window.SPLAT_NEXT.
  async function loadScript(src) {
    await new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src; s.onload = resolve; s.onerror = () => reject(new Error(`could not load ${src}`));
      document.head.append(s);
    });
    const next = window.SPLAT_NEXT;
    if (next) { window.SPLAT_NEXT = null; await loadScript(next); }
  }
  const later = () => new Promise((r) => setTimeout(r, 30));

  // Slide 4: the Lego with a footprint-size slider.
  window.initSplatViewer = function (root) {
    const canvas = root.querySelector('canvas');
    const slider = root.querySelector('input[type=range]');
    const out = root.querySelector('output');
    const status = root.querySelector('[data-status]');
    const viewer = splatViewer(canvas, { target: [0, 0, 0.2], spin: true });
    if (!viewer) { status.textContent = 'WebGL2 is not available in this browser.'; return null; }
    // Slider is logarithmic: 0 -> 1/64 of the trained size, 1 -> 1x.
    const apply = () => {
      const v = Math.pow(2, 6 * (Number(slider.value) - 1));
      out.textContent = v >= 0.1 ? `${v.toFixed(2)}×` : `${v.toFixed(3)}×`;
      viewer.setFootprint(v);
      slider.style.setProperty('--fill', `${Number(slider.value) * 100}%`);
    };
    slider.addEventListener('input', apply);
    apply();
    Promise.resolve().then(() => {
      if (!window.LEGO_SPLAT_B64) throw new Error('assets/lego-splat.js missing');
      const m = decodeLego(base64ToBuffer(window.LEGO_SPLAT_B64));
      window.LEGO_SPLAT_B64 = null;
      viewer.setModel(m);
      status.textContent = `${m.n.toLocaleString('en-US')} Gaussians`;
    }).catch((err) => { status.textContent = `Could not load the model (${err.message}).`; });
    return viewer;
  };

  // Scene viewers that start from a training camera. The model script is loaded on the first call to load().
  //   src / global: the embedded model script and the global it sets.
  //   camera: { view (column-major world-to-camera, from the walkthrough metadata), fy, height, pivot (orbit distance) }.
  //   modes: { name: { first, count } | 'centres' } for the toggle buttons ([data-mode]); the first mode is the default.
  //   layers (optional): a global, set by the same script, holding { sketch, patch, bytes: { both, sketch, patch } };
  //     it replaces modes with Sketch + Patch / Sketch only / Patch only and fills each button's [data-size].
  function sceneViewer(root, { src, global, camera, modes, layers }) {
    const canvas = root.querySelector('canvas');
    const status = root.querySelector('[data-status]');
    const buttons = [...root.querySelectorAll('[data-mode]')];
    const v = camera.view;
    const R = [[v[0], v[4], v[8]], [v[1], v[5], v[9]], [v[2], v[6], v[10]]];
    const t = [v[12], v[13], v[14]];
    const eye = [0, 1, 2].map((j) => -(R[0][j] * t[0] + R[1][j] * t[1] + R[2][j] * t[2]));
    const fwd = R[2], upAxis = R[1].map((x) => -x);
    const target = [0, 1, 2].map((j) => eye[j] + (camera.pivot ?? 3.0) * fwd[j]);
    const viewer = splatViewer(canvas, {
      up: upAxis, target, eye, minDist: 0.4, maxDist: 12, fovY: 2 * Math.atan(camera.height / 2 / camera.fy), background: [1, 1, 1],
    });
    if (!viewer) { status.textContent = 'WebGL2 is not available in this browser.'; return null; }
    let model = null, mode = Object.keys(modes)[0];
    const apply = () => {
      buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
      const m = modes[mode];
      viewer.setCentres(m === 'centres');
      if (model) viewer.setRange(m.first || 0, m.count ?? model.n);
    };
    buttons.forEach((b) => b.addEventListener('click', () => { mode = b.dataset.mode; apply(); }));
    apply();
    let loading = null;
    viewer.load = () => loading ||= (async () => {
      status.textContent = 'Loading 2.5 M Gaussians…';
      await loadScript(src);
      await later();
      const info = layers && window[layers];
      if (layers && !info) throw new Error(`${layers} missing from ${src}`);
      if (info) {
        modes = { both: {}, sketch: { first: 0, count: info.sketch }, patch: { first: info.sketch, count: info.patch } };
        root.querySelectorAll('[data-size]').forEach((el) => { el.textContent = `${(info.bytes[el.dataset.size] / 1e6).toFixed(1)} MB`; });
      }
      model = decodeSplat32(base64ToBuffer(window[global]));
      window[global] = null;
      viewer.setModel(model);
      apply();
      status.textContent = status.dataset.loaded ?? `${model.n.toLocaleString('en-US')} Gaussians`;
    })().catch((err) => { loading = null; status.textContent = 'Model not available'; status.title = err.message; console.warn(err); });
    return viewer;
  }

  // Training cameras from the walkthrough metadata: Playroom DSC05572, Truck 000001.
  const PLAYROOM_CAMERA = {
    view: [0.9979605, 0.0114627, -0.0627970, 0, -0.0407233, 0.8718824, -0.4880191, 0,
      0.0491576, 0.4895810, 0.8705710, 0, -2.9514501, 1.5500361, 3.3882363, 1],
    fy: 1040.1927567, height: 832,
  };
  const TRUCK_CAMERA = {
    view: [0.7861880, -0.0164420, -0.6177686, 0, -0.0287844, 0.9975868, -0.0631828, 0,
      0.6173167, 0.0674557, 0.7838175, 0, -1.2332420, -0.4709076, 3.9450772, 1],
    fy: 578.6701202, height: 546, pivot: 4.0, // orbit about the truck, about 4 units ahead
  };
  const CENTRES_MODES = { gaussians: {}, centres: 'centres' };

  // Original reconstructions: all Gaussians, or their centres only.
  window.initPlayroomViewer = (root) => sceneViewer(root, {
    src: 'assets/playroom-splat.js', global: 'PLAYROOM_SPLAT_B64', camera: PLAYROOM_CAMERA, modes: CENTRES_MODES,
  });
  window.initTruckViewer = (root) => sceneViewer(root, {
    src: 'assets/truck-splat.js', global: 'TRUCK_SPLAT_B64', camera: TRUCK_CAMERA, modes: CENTRES_MODES,
  });

  // r6-d3 (polynomial degree at most 3) sketch-and-patch decodes: Sketch records come first, Patch records after them.
  window.initLayersViewer = (root) => sceneViewer(root, {
    src: 'assets/playroom-r6-d3-splat.js', global: 'PLAYROOM_R6_D3_SPLAT_B64', camera: PLAYROOM_CAMERA,
    modes: { both: {}, sketch: { first: 0, count: 1864810 }, patch: { first: 1864810, count: 681306 } },
  });
  window.initTruckLayersViewer = (root) => sceneViewer(root, {
    src: 'assets/truck-r6-d3-splat.js', global: 'TRUCK_R6_D3_SPLAT_B64', camera: TRUCK_CAMERA,
    modes: { both: {}, sketch: { first: 0, count: 1324238 }, patch: { first: 1324238, count: 1216988 } },
  });

  // The money shot: r6-16-d3, all Patches (f1). Layer split and sizes come with the model.
  window.initMoneyViewer = (root) => sceneViewer(root, {
    src: 'assets/playroom-r6-16-d3-splat.js', global: 'PLAYROOM_R6_16_D3_SPLAT_B64', layers: 'PLAYROOM_R6_16_D3_LAYERS',
    camera: PLAYROOM_CAMERA, modes: { both: {}, sketch: {}, patch: {} },
  });
  window.initTruckMoneyViewer = (root) => sceneViewer(root, {
    src: 'assets/truck-r6-16-d3-splat.js', global: 'TRUCK_R6_16_D3_SPLAT_B64', layers: 'TRUCK_R6_16_D3_LAYERS',
    camera: TRUCK_CAMERA, modes: { both: {}, sketch: {}, patch: {} },
  });

  // Progressive decoding: Playroom r1b, records sorted most important first. The slide drives setRange(0, n).
  window.initProgressiveViewer = (root) => sceneViewer(root, {
    src: 'assets/playroom-r1b-sorted-splat.js', global: 'PLAYROOM_R1B_SORTED_SPLAT_B64',
    camera: PLAYROOM_CAMERA, modes: { all: {} },
  });
  // Progressive decoding, Patch first: Playroom r6-16-d3, Patches by significance, then Sketch clusters.
  window.initProgressiveSpViewer = (root) => sceneViewer(root, {
    src: 'assets/playroom-r6-16-d3-patch-first-splat.js', global: 'PLAYROOM_R6_16_D3_PF_SPLAT_B64',
    camera: PLAYROOM_CAMERA, modes: { all: {} },
  });

  // One Sketch cluster, colored by its original color, its polynomial fit, or the fit error.
  // The error ramp runs from slate (no error) through amber to red at ERROR_FULL (an RGB distance).
  const ERROR_FULL = 0.2;
  const ERROR_RAMP = [[0.20, 0.25, 0.36], [0.90, 0.63, 0.16], [0.80, 0.11, 0.18]];
  function errorColour(e) {
    const t = Math.min(e / ERROR_FULL, 1) * 2, i = Math.min(Math.floor(t), 1), f = t - i;
    return ERROR_RAMP[i].map((c, j) => c + f * (ERROR_RAMP[i + 1][j] - c));
  }
  window.initClusterViewer = function (root) {
    const canvas = root.querySelector('canvas');
    const status = root.querySelector('[data-status]');
    const buttons = [...root.querySelectorAll('[data-mode]')];
    const data = window.PLAYROOM_CLUSTER;
    if (!data) { status.textContent = 'assets/playroom-cluster.js missing'; return null; }
    const { info } = data;
    // Orbit about the cluster's centroid with its longest principal axis up, looking along its
    // thinnest axis (from the side that faces Playroom's training camera), so the cluster is seen spread out.
    const size = 2.6 * info.spread[2];
    const eye = info.centroid.map((c, j) => c - 2.4 * size * info.viewDir[j]);
    const viewer = splatViewer(canvas, {
      up: info.up, target: info.centroid, eye, minDist: 0.3 * size, maxDist: 8 * size, fovY: 0.75,
      background: [0.93, 0.935, 0.945],
    });
    if (!viewer) { status.textContent = 'WebGL2 is not available in this browser.'; return null; }
    const splat = new Uint8Array(base64ToBuffer(data.splat));
    const fit = new Uint8Array(base64ToBuffer(data.fit));
    const n = info.count;
    const colours = (mode) => {
      const b = splat.slice();
      for (let i = 0; i < n; i++) {
        const o = 32 * i + 24;
        if (mode === 'fit') { b[o] = fit[3 * i]; b[o + 1] = fit[3 * i + 1]; b[o + 2] = fit[3 * i + 2]; }
        if (mode === 'error') {
          const e = Math.hypot(splat[o] - fit[3 * i], splat[o + 1] - fit[3 * i + 1], splat[o + 2] - fit[3 * i + 2]) / 255;
          const c = errorColour(e);
          b[o] = Math.round(255 * c[0]); b[o + 1] = Math.round(255 * c[1]); b[o + 2] = Math.round(255 * c[2]);
        }
      }
      return b.buffer;
    };
    const setMode = (mode) => {
      buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
      root.classList.toggle('show-error', mode === 'error');
      viewer.setModel(decodeSplat32(colours(mode)));
    };
    buttons.forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
    setMode('original');
    status.textContent = `${info.count.toLocaleString('en-US')} Gaussians · color fit of degree ${info.colorDegree}`;
    return viewer;
  };
})();
