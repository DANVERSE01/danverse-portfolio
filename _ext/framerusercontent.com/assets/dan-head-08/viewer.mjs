// Dan's head for the DANVERSE site.
// Every pose starts from finished Cycles renders. The real shape of the head is drawn
// at the exact pose, and each spot takes its colour from the nearest renders that see
// it, so the picture keeps full studio quality while the head follows, nods, spins
// and is dragged.
const BASE = new URL('.', import.meta.url);
const RAD = Math.PI / 180;
const SIZE = 1.06;            // half of the head height, in render units
const FADE = 130;             // ms for a newly decoded view to blend in
const EDGE = .008, HAIR = .045; // width of the soft band around outlines, bare and hairy, in render units
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const smooth = (a, b, v) => { v = clamp((v - a) / (b - a), 0, 1); return v * v * (3 - 2 * v); };

// ------------------------------------------------------------ files
let manifestPromise = null;
const packPromises = new Map();
const get = async (name, priority) => {
  const res = await fetch(new URL(name, BASE), { priority });
  if (!res.ok) throw new Error(`${name}: ${res.status}`);
  return res;
};
const getManifest = () => (manifestPromise ??= get('views.json', 'high').then(r => r.json())
  .then(async manifest => { manifest.shape = shapeOf(await (await get('hull.bin', 'high')).arrayBuffer(), manifest.hull); return manifest; })
  .catch(error => { manifestPromise = null; throw error; }));
const getPack = (name, priority = 'low') => {
  let pack = packPromises.get(name);
  if (!pack) {
    pack = get(`${name}.bin`, priority).then(r => r.arrayBuffer()).then(buffer => {
      const head = new DataView(buffer).getUint32(0, true), body = 4 + head;
      const slice = part => part && new Blob([new Uint8Array(buffer, body + part[0], part[1])], { type: 'image/webp' });
      return new Map(JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, head))).map(v =>
        [`${v.y}_${v.p}`, { size: v.s, rect: v.r, lid: v.l, color: slice(v.c), eyes: slice(v.e) }]));
    }).catch(error => { packPromises.delete(name); throw error; });
    packPromises.set(name, pack);
  }
  return pack;
};
// the shape: points on a 16 bit lattice, triangles, how hairy each point is, and smooth normals worked out here
const shapeOf = (buffer, { v, f, low, size }) => {
  const lattice = new Uint16Array(buffer, 0, v * 3), index = new Uint16Array(buffer, v * 6, f * 3), hairs = new Uint8Array(buffer, v * 6 + f * 6, v);
  const spots = new Float32Array(v * 3), normals = new Float32Array(v * 3), packed = new Int8Array(v * 4);
  for (let i = 0; i < v * 3; i++) spots[i] = low[i % 3] + lattice[i] / 65535 * size;
  for (let i = 0; i < index.length; i += 3) {
    const a = index[i] * 3, b = index[i + 1] * 3, c = index[i + 2] * 3;
    const ux = spots[b] - spots[a], uy = spots[b + 1] - spots[a + 1], uz = spots[b + 2] - spots[a + 2];
    const wx = spots[c] - spots[a], wy = spots[c + 1] - spots[a + 1], wz = spots[c + 2] - spots[a + 2];
    const x = uy * wz - uz * wy, y = uz * wx - ux * wz, z = ux * wy - uy * wx;
    for (const k of [a, b, c]) { normals[k] += x; normals[k + 1] += y; normals[k + 2] += z; }
  }
  for (let i = 0; i < v; i++) {
    const k = i * 3, l = Math.hypot(normals[k], normals[k + 1], normals[k + 2]) || 1;
    for (let j = 0; j < 3; j++) packed[i * 4 + j] = Math.round((normals[k + j] /= l) * 127);
    packed[i * 4 + 3] = hairs[i];
  }
  return { lattice, index, hairs, spots, normals, packed };
};

// ------------------------------------------------------------ shaders
const POINT = `#version 300 es
precision highp float;
in vec3 spot;             // in the box around the head
in vec4 normal;           // and how hairy it is there
in vec2 side;             // the band outside the outline: how far out in render units, and 0..1 across it
uniform vec3 low;
uniform float size;
uniform mat3 turn;        // head -> pose
uniform vec2 lens;        // camera distance, half frame
`;
const VERTEX = `${POINT}
precision highp sampler2D;
uniform vec4 place;       // cos, sin (roll) * scale, offset y, aspect
uniform bool band;        // drawing the band outside the outline
uniform mat3 turns[4];    // head -> each render
uniform vec4 rects[4], weights;
uniform sampler2D shape0, shape1, shape2, shape3;
out vec3 at, face, edge;     // edge: how far out, 0..1 across, how hairy
out vec4 slip, rest;
// A render's own outline lies a little further round the head than the wanted one: walk out
// from this spot to where the surface ends there. Gives the way to go and the depth found.
vec2 trace(sampler2D shape, mat3 pose, vec4 rect, vec3 o, vec3 n, float w){
  if (w <= 0.) return vec2(-1., 0.);
  vec3 p = pose * o;
  vec2 way = (pose * n).xz; way /= max(length(way), 1e-4);
  float last = p.y, gone = 0.;
#define DEPTH(far) textureLod(shape, clamp((vec2(p.x + way.x * (far), -p.z - way.y * (far)) * (lens.x / (lens.x + p.y) / lens.y) * .5 + .5 - rect.xy) / rect.zw, 0., 1.) * vec2(.5, 1.), 0.).r * 6. - 3.
  for (int k = 0; k < 24; k++) {
    float d = DEPTH(float(k) * .005);
    if (k == 0 && p.y - d > .32) return vec2(-1., 0.);     // something else is in front
    if (d > last + (k == 0 ? .06 : .1)) {
      if (k > 0) for (float part = .0025; part > .0005; part *= .5) { float e = DEPTH(gone + part); if (e < last + .1) { gone += part; last = e; } }
      return vec2(gone, last);
    }
    last = d; gone = float(k) * .005;
  }
  return vec2(-1., 0.);
}
void main(){
  vec3 p = turn * (low + spot * size), n = turn * normal.xyz;
  p.xz += side.x * n.xz / max(length(n.xz), 1e-4);
  at = p * turn; face = normal.xyz; edge = vec3(side, normal.w);
  slip = vec4(0.); rest = vec4(0.);
  if (band) {
    vec2 a = trace(shape0, turns[0], rects[0], spot, normal.xyz, weights.x), b = trace(shape1, turns[1], rects[1], spot, normal.xyz, weights.y),
      c = trace(shape2, turns[2], rects[2], spot, normal.xyz, weights.z), d = trace(shape3, turns[3], rects[3], spot, normal.xyz, weights.w);
    slip = vec4(a.x, b.x, c.x, d.x); rest = vec4(a.y, b.y, c.y, d.y);
  }
  vec2 q = p.xz * (lens.x / (lens.x + p.y));
  gl_Position = vec4((q.x * place.x - q.y * place.y) * place.w, q.x * place.y + q.y * place.x + place.z, (p.y + (side.x > 0. || side.y < 0. ? .03 : 0.)) / 3., 1.);
}`;
// how far the surface is at the wanted pose, over the canvas
const WALL = `${POINT}
uniform vec4 place;
void main(){
  vec3 p = turn * (low + spot * size);
  vec2 q = p.xz * (lens.x / (lens.x + p.y));
  gl_Position = vec4((q.x * place.x - q.y * place.y) * place.w, q.x * place.y + q.y * place.x + place.z, p.y / 3., 1.);
}`;
// how far the surface is in one render, over the crop of that render; once as it is and
// once with the hair around it, to keep away from hair that hangs over something behind it
const SHAPE = `${POINT}
uniform vec4 rect;
void main(){
  vec3 p = turn * (low + spot * size), n = turn * normal.xyz;
  p.xz += side.x * n.xz / max(length(n.xz), 1e-4);
  vec2 q = p.xz * (lens.x / (lens.x + p.y) / lens.y);
  gl_Position = vec4((vec2(q.x, -q.y) * .5 + .5 - rect.xy) / rect.zw * 2. - 1., p.y / 3., 1.);
}`;
const EMPTY = `#version 300 es
void main(){}`;
const FRAGMENT = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec3 at, face, edge;
in vec4 slip, rest;
uniform mat3 turn, turns[4];          // head -> pose, head -> each render
uniform vec4 rects[4], eyes[4], weights, shut;
uniform vec2 lens;
uniform vec4 place;
uniform bool band;                    // drawing the band outside the outline
uniform sampler2D wall;               // the surface at the wanted pose, over the canvas
uniform sampler2D color0, color1, color2, color3, eye0, eye1, eye2, eye3, shape0, shape1, shape2, shape3;
out vec4 color;
vec4 sum = vec4(0.);
float total = 0.;
bool over = false;                    // the band hangs over something further back
vec3 inward;                          // band: from this spot to its mirror image inside the outline
float fringe;                         // band: how solid a plain soft edge is here
void look(sampler2D picture, sampler2D lids, sampler2D shape, mat3 pose, vec4 rect, vec4 eye, float w, float closed, float go, float own){
  if (w <= 0.) return;
  vec3 p = pose * at;
  if (band) { vec2 way = (pose * face).xz; p.xz += max(go, 0.) * way / max(length(way), 1e-4); } else own = p.y;
  vec2 q = p.xz * (lens.x / (lens.x + p.y) / lens.y), uv = (vec2(q.x, -q.y) * .5 + .5 - rect.xy) / rect.zw;
  vec4 c = texture(picture, uv, -.5);
  if (closed > 0.) {
    vec2 e = (uv - eye.xy) / eye.zw, i = clamp(e, .004, .996), m = smoothstep(vec2(0.), vec2(.1), min(e, 1. - e));
    vec4 h = texture(lids, vec2(i.x, i.y * .5)), s = texture(lids, vec2(i.x, .5 + i.y * .5));
    c = mix(c, closed < .55 ? mix(c, h, closed / .55) : mix(h, s, (closed - .55) / .45), m.x * m.y);
  }
  // is this spot in the open there, or behind something?
  vec2 t = 1. / vec2(textureSize(shape, 0)), g = clamp(uv, 0., 1.) * vec2(.5, 1.);
  vec4 d = vec4(texture(shape, g + t * vec2(-1., -.4)).r, texture(shape, g + t * vec2(.4, -1.)).r,
    texture(shape, g + t * vec2(1., .4)).r, texture(shape, g + t * vec2(-.4, 1.)).r) * 6. - 3.;
  vec4 behind = smoothstep(vec4(.03), vec4(.075), own - d);
  float open = 1. - max(max(behind.x, behind.y), max(behind.z, behind.w));
  float clear = 1. - smoothstep(.08, .16, own - texture(shape, g + vec2(.5, 0.)).r * 6. + 3.);
  if (band) {                         // outside the outline: only hair and soft edge, not what that render has further back
    float near = min(min(d.x, d.y), min(d.z, d.w)), further = near < 2.5 && !over ? smoothstep(.04, .09, near - own - .16 * (1. - smoothstep(.004, .014, edge.x))) : 0.;
    // hair in front of the neck: the hair is what is dark there
    float dark = (1. - smoothstep(.2, .42, c.r / max(c.a, .01))) * (1. - smoothstep(.026, .044, edge.x));
    c = mix(c, vec4(min(c.rgb, c.a * .12), c.a) * dark, further);
    float fair = go < 0. ? 0. : open * clear * (1. - further * (1. - edge.z));
    // no outline to go by in this render: carry on with what is just inside
    vec3 m = pose * (at + inward); q = m.xz * (lens.x / (lens.x + m.y) / lens.y); q = (vec2(q.x, -q.y) * .5 + .5 - rect.xy) / rect.zw;
    vec4 plain = mix(c, texture(picture, q, -.5), edge.z) * fringe;
    float seen = 1. - smoothstep(.05, .12, m.y - texture(shape, clamp(q, 0., 1.) * vec2(.5, 1.)).r * 6. + 3.);
    c = mix(plain, c, fair / (fair + .004)); w *= w * w; w *= fair + .004 * (.05 + .95 * seen);
  } else w *= .0005 + open * mix(.02, 1., clear) * mix(.05, 1., smoothstep(-.05, .6, -(pose * face).y));
  sum += c * w; total += w;
}
bool solid(vec2 p){ return texelFetch(wall, clamp(ivec2(p), ivec2(0), textureSize(wall, 0) - 1), 0).r < .999; }
void main(){
  over = band && solid(gl_FragCoord.xy);
  vec3 n = turn * face;
  inward = -(vec3(n.x, 0., n.z) / max(length(n.xz), 1e-4) * (edge.x * 1.6 + .004)) * turn;
  fringe = 1. - smoothstep(mix(.002, .004, edge.z), mix(.005, .018, edge.z), edge.x);
  look(color0, eye0, shape0, turns[0], rects[0], eyes[0], weights.x, shut.x, slip.x, rest.x);
  look(color1, eye1, shape1, turns[1], rects[1], eyes[1], weights.y, shut.y, slip.y, rest.y);
  look(color2, eye2, shape2, turns[2], rects[2], eyes[2], weights.z, shut.z, slip.z, rest.z);
  look(color3, eye3, shape3, turns[3], rects[3], eyes[3], weights.w, shut.w, slip.w, rest.w);
  vec4 c = sum / max(total, 1e-9);
  if (band) {                           // over the rest of the head only hair shows
    color = c * (1. - smoothstep(.55, 1., edge.y)) * (over ? max(smoothstep(.2, .6, edge.z) * (1. - smoothstep(.22, .4, c.r / max(c.a, .01))), 1. - smoothstep(.0015, .004, edge.x)) : 1.);
    return;
  }
  // the edge is as soft as in the renders, unless there is more of the head behind it
  vec2 out_ = vec2(n.x * place.x - n.z * place.y, n.x * place.y + n.z * place.x);
  float inner = solid(gl_FragCoord.xy + out_ / max(length(out_), 1e-5) * 7.) ? 1. : smoothstep(.12, .4, -n.y);
  c = vec4(c.rgb / max(c.a, .02), 1.) * mix(c.a, 1., inner);
  if (c.a < .006) discard;
  color = c;
}`;

export async function mount(host, options) {
  const manifest = await getManifest();
  const { baseYaw = 0, bleed = .3, fill = .65 } = options;
  const canvas = document.createElement('canvas');
  Object.assign(canvas.style, { position: 'absolute', display: 'block', pointerEvents: 'none',
    left: `${-bleed * 100}%`, top: `${-bleed * 100}%`, width: `${(1 + 2 * bleed) * 100}%`, height: `${(1 + 2 * bleed) * 100}%` });
  canvas.setAttribute('aria-hidden', 'true');
  const gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: true, depth: true });
  if (!gl) throw new Error('WebGL2 unavailable; the still stays');

  // ---------------------------------------------------------- view grid
  const views = new Map(), columns = new Map();
  for (const [pack, list] of Object.entries(manifest.packs)) for (const [yaw, pitch] of list) {
    const view = { yaw, pitch, pack, key: `${yaw}_${pitch}`, state: 0, born: 0, used: 0, bytes: 0, gpu: null };
    views.set(view.key, view);
    if (!columns.has(yaw)) columns.set(yaw, []);
    columns.get(yaw).push(view);
  }
  const yaws = [...columns.keys()].sort((a, b) => a - b), first = yaws[0];
  for (const rows of columns.values()) rows.sort((a, b) => a.pitch - b.pitch);
  const ring = yaws.map(yaw => columns.get(yaw).find(v => v.pitch === 0));
  const bracket = (list, value, read) => {
    let i = 0;
    while (i < list.length - 2 && read(list[i + 1]) <= value) i++;
    const a = read(list[i]), b = read(list[i + 1]);
    return [i, smooth(.22, .78, (value - a) / (b - a))];
  };
  const select = (yaw, pitch) => {
    const y = first + (((yaw - first) % 360) + 360) % 360, loop = [...yaws, first + 360], out = [];
    const [i, t] = bracket(loop, y, v => v);
    for (const [column, w] of [[loop[i], 1 - t], [i + 1 === yaws.length ? first : loop[i + 1], t]]) {
      if (w <= 0) continue;
      const rows = columns.get(column), [j, s] = bracket(rows, pitch, v => v.pitch);
      if (s < 1) out.push([rows[j], w * (1 - s)]);
      if (s > 0) out.push([rows[j + 1], w * s]);
    }
    return out;
  };

  // ---------------------------------------------------------- GPU
  const FINS = 9000, ribbon = new Float32Array(FINS * 36), facing = new Float32Array(manifest.hull.v);
  let program, shaper, waller, at, shaped, walled, blank, desk, wall, body, fins, strip, lost = false;
  const texture = (source, filter, mip) => {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (source) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, source);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mip ? gl.LINEAR_MIPMAP_LINEAR : filter);
    if (mip) gl.generateMipmap(gl.TEXTURE_2D);
    return tex;
  };
  const setup = () => {
    const compile = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    };
    const link = (vertex, fragment) => {
      const result = gl.createProgram();
      gl.attachShader(result, compile(gl.VERTEX_SHADER, vertex));
      gl.attachShader(result, compile(gl.FRAGMENT_SHADER, fragment));
      ['spot', 'normal', 'side'].forEach((name, slot) => gl.bindAttribLocation(result, slot, name));
      gl.linkProgram(result);
      if (!gl.getProgramParameter(result, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(result));
      return result;
    };
    program = link(VERTEX, FRAGMENT); shaper = link(SHAPE, EMPTY); waller = link(WALL, EMPTY);
    const names = (of, list) => Object.fromEntries(list.map(name => [name, gl.getUniformLocation(of, name)]));
    at = names(program, ['low', 'size', 'turn', 'lens', 'place', 'band', 'turns', 'rects', 'eyes', 'weights', 'shut']);
    shaped = names(shaper, ['low', 'size', 'turn', 'lens', 'rect']);
    walled = names(waller, ['low', 'size', 'turn', 'lens', 'place']);
    const { shape, hull } = manifest;
    body = gl.createVertexArray(); gl.bindVertexArray(body);
    for (const [slot, data, type, width, stride] of [[0, shape.lattice, gl.UNSIGNED_SHORT, 3, 6], [1, shape.packed, gl.BYTE, 4, 4]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(slot);
      gl.vertexAttribPointer(slot, width, type, true, stride, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, shape.index, gl.STATIC_DRAW);
    fins = gl.createVertexArray(); gl.bindVertexArray(fins);
    gl.bindBuffer(gl.ARRAY_BUFFER, strip = gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, ribbon.byteLength, gl.DYNAMIC_DRAW);
    for (const [slot, width, offset] of [[0, 3, 0], [1, 4, 12], [2, 2, 28]]) { gl.enableVertexAttribArray(slot); gl.vertexAttribPointer(slot, width, gl.FLOAT, false, 36, offset); }
    const pairs = new Uint16Array(FINS * 6);
    for (let i = 0; i < FINS; i++) pairs.set([0, 1, 2, 2, 1, 3].map(k => i * 4 + k), i * 6);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, pairs, gl.STATIC_DRAW);
    gl.bindVertexArray(body);
    for (const [which, uniforms] of [[shaper, shaped], [waller, walled], [program, at]]) {
      gl.useProgram(which);
      gl.uniform3fv(uniforms.low, hull.low); gl.uniform1f(uniforms.size, hull.size); gl.uniform2f(uniforms.lens, manifest.dist, manifest.half);
    }
    ['color', 'eye', 'shape'].forEach((kind, j) => { for (let i = 0; i < 4; i++) gl.uniform1i(gl.getUniformLocation(program, kind + i), j * 4 + i); });
    gl.uniform1i(gl.getUniformLocation(program, 'wall'), 12);
    gl.clearColor(0, 0, 0, 0); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    blank = texture(null, gl.LINEAR);
    desk = gl.createFramebuffer(); wall = null; fit();
  };
  const triangles = () => gl.drawElements(gl.TRIANGLES, manifest.shape.index.length, gl.UNSIGNED_SHORT, 0);
  const depthMap = (w, h) => {
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT16, w, h);
    for (const [name, value] of [['WRAP_S', 'CLAMP_TO_EDGE'], ['WRAP_T', 'CLAMP_TO_EDGE'], ['MIN_FILTER', 'NEAREST'], ['MAG_FILTER', 'NEAREST']]) gl.texParameteri(gl.TEXTURE_2D, gl[`TEXTURE_${name}`], gl[value]);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  };
  const into = (tex, paint) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, desk);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, tex, 0);
    gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE);
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.clear(gl.DEPTH_BUFFER_BIT);
    paint();
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, null, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  };
  const fit = () => { if (wall) gl.deleteTexture(wall); wall = depthMap(canvas.width, canvas.height); };
  // where the surface turns away from the camera: a ribbon of quads standing out from that line
  const outline = turn => {
    const { spots, normals, index, hairs } = manifest.shape, [cx, cy, cz] = turn[1].map(v => -manifest.dist * v);
    for (let i = 0, k = 0; i < facing.length; i++, k += 3)
      facing[i] = (spots[k] - cx) * normals[k] + (spots[k + 1] - cy) * normals[k + 1] + (spots[k + 2] - cz) * normals[k + 2];
    let n = 0, o = 0;
    const cross = (a, b) => {
      const t = facing[a] / (facing[a] - facing[b]), u = 1 - t, i = a * 3, j = b * 3, hairy = (hairs[a] * u + hairs[b] * t) / 127, wide = EDGE + (HAIR - EDGE) * hairy;
      for (let edge = 0; edge < 2; edge++) {
        for (let c = 0; c < 3; c++) { ribbon[o + c] = spots[i + c] * u + spots[j + c] * t; ribbon[o + 3 + c] = normals[i + c] * u + normals[j + c] * t; }
        ribbon[o + 6] = hairy; ribbon[o + 7] = edge * wide; ribbon[o + 8] = edge || -1e-6; o += 9;
      }
    };
    const quad = i => {
      const a = index[i], b = index[i + 1], c = index[i + 2], A = facing[a] < 0, B = facing[b] < 0, C = facing[c] < 0;
      if (A !== B && A !== C) { cross(a, b); cross(a, c); } else if (B !== A && B !== C) { cross(b, c); cross(b, a); } else { cross(c, a); cross(c, b); }
      n++;
    };
    const late = [];                       // hair goes over skin
    for (let i = 0; i < index.length && n < FINS; i += 3) {
      const a = facing[index[i]] < 0, b = facing[index[i + 1]] < 0, c = facing[index[i + 2]] < 0;
      if (a === b && b === c) continue;
      if (hairs[index[i]] + hairs[index[i + 1]] + hairs[index[i + 2]] > 150) late.push(i); else quad(i);
    }
    for (const i of late) if (n < FINS) quad(i);
    return n;
  };
  const ribbons = (n, uniforms) => {
    gl.bindVertexArray(fins); gl.bindBuffer(gl.ARRAY_BUFFER, strip); gl.bufferSubData(gl.ARRAY_BUFFER, 0, ribbon, 0, n * 36);
    gl.uniform3f(uniforms.low, 0, 0, 0); gl.uniform1f(uniforms.size, 1);
    gl.drawElements(gl.TRIANGLES, n * 6, gl.UNSIGNED_SHORT, 0);
    gl.uniform3fv(uniforms.low, manifest.hull.low); gl.uniform1f(uniforms.size, manifest.hull.size);
    gl.bindVertexArray(body);
  };
  // distance of the surface in one render, to know which spots that render really shows
  const measure = (view, size) => {
    const w = Math.max(8, Math.round(view.rect[2] * size)), h = Math.max(8, Math.round(view.rect[3] * size)), tex = depthMap(w * 2, h), from = matrix(view.yaw * RAD, view.pitch * RAD);
    into(tex, () => {
      gl.useProgram(shaper); gl.uniform4fv(shaped.rect, view.rect);
      gl.uniformMatrix3fv(shaped.turn, false, columnsOf(from));
      for (const x of [0, w]) { gl.viewport(x, 0, w, h); triangles(); }
      ribbons(outline(from), shaped);
    });
    return { tex, bytes: w * h * 4 };
  };
  const matrix = (yaw, pitch) => {           // Rx(pitch) * Rz(yaw), rows
    const c = Math.cos(yaw), s = Math.sin(yaw), k = Math.cos(pitch), n = Math.sin(pitch);
    return [[c, -s, 0], [k * s, k * c, -n], [n * s, n * c, k]];
  };
  const columnsOf = m => [0, 1, 2].flatMap(c => [m[0][c], m[1][c], m[2][c]]);
  setup();

  // ---------------------------------------------------------- decoding, newest need first
  const roomy = (navigator.deviceMemory || 8) >= 8 && matchMedia('(pointer:fine)').matches;
  const budget = (roomy ? 230 : 110) * 1048576;
  let disposed = false, running = 0, clock = 0, detail = 1, memory = 0;
  const queue = new Map();
  const release = view => {
    if (!view.gpu) return;
    for (const tex of [view.gpu.color, view.gpu.shape, view.gpu.eyes]) if (tex && tex !== blank) gl.deleteTexture(tex);
    memory -= view.bytes; view.gpu = null; view.state = 0;
  };
  const trim = () => {
    if (memory <= budget) return;
    const now = performance.now();
    const old = [...views.values()].filter(v => v.gpu && now - v.used > 1500).sort((a, b) => a.used - b.used);
    for (const view of old) { if (memory <= budget) break; release(view); }
  };
  const decode = async view => {
    const file = (await getPack(view.pack, queue.size > 12 ? 'low' : 'high')).get(view.key), [, , w, h] = file.rect;
    const scale = Math.min(1, detail * manifest.front / file.size);
    const opts = { premultiplyAlpha: 'premultiply', colorSpaceConversion: 'none' };
    const small = scale < .95 ? { ...opts, resizeWidth: Math.round(w * scale), resizeHeight: Math.round(h * scale), resizeQuality: 'high' } : opts;
    const [color, eyes] = await Promise.all([createImageBitmap(file.color, small), file.eyes && createImageBitmap(file.eyes, opts)]);
    if (!disposed && !lost) {
      const again = !!view.gpu; release(view);
      const [x, y] = file.rect, s = file.size;
      view.rect = [x / s, y / s, w / s, h / s];
      const shape = measure(view, 800);
      view.gpu = { color: texture(color, gl.LINEAR, true), shape: shape.tex, eyes: eyes ? texture(eyes, gl.LINEAR, true) : blank };
      view.bytes = (color.width * color.height * 1.33 + (eyes ? eyes.width * eyes.height * 1.33 : 0)) * 4 + shape.bytes;
      memory += view.bytes;
      view.eyes = file.lid ? [(file.lid[0] - x) / w, (file.lid[1] - y) / h, file.lid[2] / w, file.lid[3] / h] : [0, 0, 1, 1];
      view.detail = scale; view.state = 2; view.born = again ? 0 : performance.now(); view.used = performance.now();
      trim();
    }
    for (const bitmap of [color, eyes]) bitmap?.close();
  };
  const pump = () => {
    while (running < 4 && queue.size && !disposed && !lost) {
      let best = null, rank = Infinity;
      for (const [view, value] of queue) if (value < rank) { best = view; rank = value; }
      queue.delete(best); best.state = Math.max(best.state, 1); best.busy = true; running++;
      decode(best).catch(error => { best.state = best.gpu ? 2 : 0; best.failed = performance.now(); console.warn('[DanHead]', error); })
        .finally(() => { running--; best.busy = false; if (!disposed) { wake(); pump(); } });
    }
  };
  // rank: smaller is sooner
  const need = (view, rank) => {
    const stale = view.gpu && view.detail < .95 && view.detail < Math.min(1, detail) * .78;
    if ((view.state === 2 && !stale) || view.busy || performance.now() - (view.failed || -1e9) < 4000) return;
    if (!(queue.get(view) <= rank)) queue.set(view, rank);
  };

  // ---------------------------------------------------------- drawing
  const pose = { yaw: 0, pitch: 0, roll: 0, y: 0, shut: 0, flat: 0 };
  let ratio = 1, drawn = [];
  const resize = () => {
    const w = (host.clientWidth || 1) * (1 + 2 * bleed), h = (host.clientHeight || 1) * (1 + 2 * bleed);
    const crisp = matchMedia('(pointer:fine) and (min-width: 1024px)').matches && (navigator.deviceMemory || 8) >= 8 && w * h <= 700000;
    ratio = crisp ? 2 : Math.min(devicePixelRatio || 1, 2);
    const W = Math.max(1, Math.round(w * ratio)), H = Math.max(1, Math.round(h * ratio));
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; if (!lost) fit(); }
    detail = framePixels() * 1.12 / manifest.front;
    draw(performance.now());
  };
  // head half-height in canvas half-heights, same rule as the previous model
  const headScale = () => fill / (1 + 2 * bleed) * Math.min(1, canvas.width / canvas.height);
  const framePixels = () => headScale() * canvas.height * manifest.half / SIZE;
  function draw(now) {
    if (lost || disposed) return false;
    const yaw = pose.yaw / RAD, pitch = clamp(pose.pitch / RAD, -34, 34);
    const wanted = select(yaw, pitch * (1 - pose.flat)), layers = new Map();
    let total = 0;
    for (const [view, w] of wanted) {
      if (view.state !== 2) { need(view, 0); continue; }
      need(view, 5);
      const g = w * (view.born ? Math.min(1, (now - view.born) / FADE) : 1);
      if (g > 0) { layers.set(view, g); total += g; }
    }
    if (total < .999) {                        // cover what is still decoding with the closest finished view
      let best = null, score = Infinity;
      for (const view of views.values()) if (view.state === 2) {
        const dy = Math.abs(((yaw - view.yaw) % 360 + 540) % 360 - 180), dp = pitch - view.pitch, d = dy * dy + dp * dp;
        if (d < score) { score = d; best = view; }
      }
      if (best) { layers.set(best, (layers.get(best) || 0) + 1 - total); total = 1; }
    }
    pump();
    gl.viewport(0, 0, canvas.width, canvas.height);
    drawn = [];
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!layers.size) return false;
    const list = [...layers].sort((a, b) => b[1] - a[1]).slice(0, 4), share = list.reduce((sum, [, w]) => sum + w, 0);
    const k = headScale() / SIZE, turns = new Float32Array(36), rects = new Float32Array(16), eyes = new Float32Array(16), weights = [0, 0, 0, 0], shut = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      const [view, w] = list[i] || [];
      if (view) {
        turns.set(columnsOf(matrix(view.yaw * RAD, view.pitch * RAD)), i * 9); rects.set(view.rect, i * 4); eyes.set(view.eyes, i * 4);
        weights[i] = w / share; shut[i] = view.gpu.eyes === blank ? 0 : pose.shut;
        view.used = now; drawn.push([view.key, +w.toFixed(3)]);
      }
      ['color', 'eyes', 'shape'].forEach((kind, j) => { gl.activeTexture(gl.TEXTURE0 + j * 4 + i); gl.bindTexture(gl.TEXTURE_2D, view ? view.gpu[kind] : blank); });
    }
    const place = [Math.cos(pose.roll) * k, Math.sin(pose.roll) * k, pose.y * k, canvas.height / canvas.width], turn = columnsOf(matrix(pose.yaw, pitch * RAD));
    into(wall, () => {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(waller); gl.uniform4fv(walled.place, place); gl.uniformMatrix3fv(walled.turn, false, turn); triangles();
    });
    gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_2D, wall);
    gl.useProgram(program); gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform4fv(at.place, place); gl.uniformMatrix3fv(at.turn, false, turn);
    gl.uniformMatrix3fv(at.turns, false, turns); gl.uniform4fv(at.rects, rects); gl.uniform4fv(at.eyes, eyes);
    gl.uniform4fv(at.weights, weights); gl.uniform4fv(at.shut, shut);
    gl.enable(gl.CULL_FACE); gl.uniform1i(at.band, 0); triangles();
    gl.disable(gl.CULL_FACE); gl.enable(gl.BLEND); gl.depthMask(false); // then the soft band, fading outwards
    gl.uniform1i(at.band, 1); ribbons(outline(matrix(pose.yaw, pitch * RAD)), at);
    gl.disable(gl.BLEND); gl.depthMask(true);
    gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE0);
    return total >= .999 && wanted.every(([view]) => view.state === 2 && now - view.born >= FADE);
  }

  // ---------------------------------------------------------- motion (same behaviour as the previous model)
  const follow = !!options.follow, rest = baseYaw * RAD;
  let goal = rest, base = rest, frame = 0, visible = true, last = 0, settled = false;
  const aim = { x: 0, y: 0 }, eased = { x: 0, y: 0 };
  const NOD = .9, CROUCH = .6, JUMP = 2.5, BOUNCE = 2 * Math.PI / 1.7;
  let nodAt = -1, nodPower = 1, jumpAt = -1, jumpWait = 0, blinkAt = -1, blinks = 1, blinkTimer = 0;
  let drag = null, turn = 0, tilt = 0, suppressClick = 0;
  const wake = () => { if (!frame && visible && !disposed) frame = requestAnimationFrame(tick); };
  const nodAngle = now => {
    if (nodAt < 0) return 0;
    const t = (now - nodAt) / 1000;
    if (t >= NOD) { nodAt = -1; return 0; }
    return options.nodAngle * nodPower * RAD * Math.sin(2 * Math.PI * t / .42) * (1 - t / NOD);
  };
  const jumpPose = now => {
    if (jumpAt < 0) return [0, 0, 0, 0];
    const t = (now - jumpAt) / 1000;
    if (t >= JUMP) { jumpAt = -1; return [0, 0, 0, 0]; }
    let lift; const reach = SIZE * .5;
    if (t < CROUCH) lift = reach * -(Math.cos(Math.PI * t / CROUCH) - 1) / 2;
    else { const e = t - CROUCH; lift = reach * Math.exp(-2.4 * e) * Math.cos(BOUNCE * e) * smooth(0, 1, (1.9 - e) / .45); }
    const u = Math.min(1, t / 1.5), spin = (u < .5 ? 4 * u * u * u : 1 - (-2 * u + 2) ** 3 / 2) * Math.PI * 2;
    return [lift, spin, .06 * Math.sin(t * 3.4) * Math.max(0, 1 - t / JUMP), smooth(0, .22, t) * (1 - smooth(1.45, 1.8, t))];
  };
  const lidPose = now => {
    if (blinkAt < 0) return 0;
    let t = (now - blinkAt) / 1000; const n = Math.floor(t / .37);
    if (n >= blinks) { blinkAt = -1; return 0; }
    t -= n * .37;
    if (t < .08) return (t / .08) ** 2;
    if (t < .15) return 1;
    return t < .3 ? 1 - smooth(0, 1, (t - .15) / .15) : 0;
  };
  function tick(now) {
    frame = 0;
    if (disposed || lost) return;
    if (!drag) { turn *= .89; tilt *= .89; if (Math.abs(turn) + Math.abs(tilt) < 1e-4) turn = tilt = 0; }
    eased.x += (aim.x - eased.x) * options.ease; eased.y += (aim.y - eased.y) * options.ease;
    if (jumpWait && (now > jumpWait || ring.every(v => v.state === 2))) { jumpWait = 0; jumpAt = now; }
    const [lift, spin, sway, flat] = jumpPose(now), dt = last ? Math.min(64, now - last) : 16; last = now;
    base += (goal - base) * (1 - Math.exp(-dt / 160)); if (Math.abs(goal - base) < 1e-4) base = goal;
    const s = now / 1000, wave = (amount, period, phase) => options.float ? amount * Math.sin(s * 2 * Math.PI / period + phase) : 0;
    pose.yaw = base + eased.x + spin + turn;
    pose.pitch = eased.y + nodAngle(now) + wave(.025, 4.3, .4) + tilt;
    pose.roll = sway + wave(.035, 5.1, 1.3);
    pose.y = lift + wave(SIZE * .06, 3.4, 0);
    pose.shut = lidPose(now); pose.flat = flat;
    const complete = draw(now);
    if (complete && !settled) { settled = true; ready?.(); }
    if (goal === base) last = 0;
    if (!complete || goal !== base || turn || tilt || options.float || nodAt >= 0 || jumpAt >= 0 || jumpWait || blinkAt >= 0
      || Math.abs(aim.x - eased.x) + Math.abs(aim.y - eased.y) > 1e-4) wake();
  }

  // ---------------------------------------------------------- interaction
  const interactive = target => target?.closest?.('a,button,[role="img"],input,textarea');
  const hit = (x, y) => {
    const box = canvas.getBoundingClientRect();
    if (x < box.left || x > box.right || y < box.top || y > box.bottom || lost) return false;
    draw(performance.now());
    const pixel = new Uint8Array(4);
    gl.readPixels(Math.floor((x - box.left) / box.width * canvas.width), Math.floor((box.bottom - y) / box.height * canvas.height), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    return pixel[3] > 90;
  };
  const blink = (times = 1) => { if (disposed || blinkAt >= 0) return; blinks = times; blinkAt = performance.now(); wake(); };
  const nod = (power = 1) => { nodPower = power; nodAt = performance.now(); wake(); };
  const scheduleBlink = () => {
    clearTimeout(blinkTimer);
    if (!disposed && options.blink) blinkTimer = setTimeout(() => {
      if (visible && !document.hidden) blink(Math.random() < .25 ? 2 : 1);
      scheduleBlink();
    }, 1500 + Math.random() * 2000);
  };
  const loadRing = rank => { ring.forEach(v => need(v, rank + Math.abs(((v.yaw - baseYaw) % 360 + 540) % 360 - 180) / 360)); pump(); };
  const onClick = event => {
    if (performance.now() < suppressClick || !options.jump || jumpAt >= 0 || jumpWait || interactive(event.target) || !hit(event.clientX, event.clientY)) return;
    loadRing(1); jumpWait = performance.now() + 1400; blink(); wake();
  };
  const onMove = event => {
    if (drag && event.pointerId === drag.id) {
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      drag.moved = true;
      const scale = Math.PI / Math.max(100, host.clientHeight * fill);
      turn = drag.turn + dx * scale; tilt = clamp(drag.tilt + dy * scale, -.42, .42);
      wake(); return;
    }
    const box = host.getBoundingClientRect(), cx = box.left + box.width / 2, cy = box.top + box.height / 2;
    const x = event.clientX - cx, y = event.clientY - cy;
    const u = clamp(x / Math.max(1, x < 0 ? cx : innerWidth - cx), -1, 1), v = clamp(y / Math.max(1, y < 0 ? cy : innerHeight - cy), -1, 1);
    aim.x = u * options.maxYaw * RAD; aim.y = v * (v < 0 ? options.maxPitchUp : options.maxPitch) * RAD; wake();
  };
  const onDown = event => {
    if (!event.isPrimary || event.button !== 0 || jumpAt >= 0 || interactive(event.target) || !hit(event.clientX, event.clientY)) return;
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY, turn, tilt, moved: false };
    if (event.pointerType === 'mouse') event.preventDefault();
    loadRing(1);
  };
  const onUp = event => {
    if (!drag || (event.type !== 'blur' && event.pointerId !== drag.id)) return;
    if (drag.moved) suppressClick = performance.now() + 300;
    drag = null; wake();
  };
  const trigger = node => !!(options.nodTrigger && node?.closest?.(`#${CSS.escape(options.nodTrigger)}`));
  const onOver = event => { if (trigger(event.target) && !trigger(event.relatedTarget)) nod(); };
  const onTouch = event => { if (event.pointerType !== 'mouse' && trigger(event.target)) nod(); };
  const onLost = event => { event.preventDefault(); lost = true; };
  const onRestored = () => {
    for (const view of views.values()) { view.gpu = null; view.state = 0; } memory = 0; lost = false; setup(); resize(); wake();
  };
  const touchAction = host.style.touchAction, bound = [];
  const on = (target, name, handler, opts) => { target.addEventListener(name, handler, opts); bound.push(() => target.removeEventListener(name, handler, opts)); };
  if (options.bus) { options.bus.talk = () => nod(.4); options.bus.face = on => { goal = on ? 0 : rest; wake(); }; }
  on(canvas, 'webglcontextlost', onLost); on(canvas, 'webglcontextrestored', onRestored);
  const sizes = new ResizeObserver(resize), sight = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; if (visible) wake(); });

  let ready = null, idle = 0;
  const dispose = () => {
    if (disposed) return; disposed = true;
    clearTimeout(blinkTimer); clearTimeout(idle); if (frame) cancelAnimationFrame(frame);
    bound.forEach(off => off()); sizes.disconnect(); sight.disconnect(); queue.clear();
    if (follow) host.style.touchAction = touchAction;
    for (const view of views.values()) release(view);
    canvas.remove(); gl.getExtension('WEBGL_lose_context')?.loseContext();
  };
  canvas.danHead = () => ({ ...pose, yaw: pose.yaw / RAD, pitch: pose.pitch / RAD, roll: pose.roll / RAD, drawn, detail, ratio,
    ready: [...views.values()].filter(v => v.state === 2).length, total: views.size, queued: queue.size + running, memory: Math.round(memory / 1048576), jumping: jumpAt >= 0, dragging: !!drag });
  canvas.style.opacity = '0';
  host.appendChild(canvas); base = rest; resize(); sizes.observe(host); sight.observe(host);

  // The first frame is complete before the still is taken away.
  await new Promise((resolve, reject) => {
    ready = resolve; setTimeout(() => settled || reject(new Error('head views did not load')), 20000);
    const start = () => { if (!disposed) { const now = performance.now(); pose.yaw = rest; frame ||= requestAnimationFrame(tick); return now; } };
    start();
  }).catch(error => { dispose(); throw error; });
  canvas.style.opacity = '';
  if (follow) {
    host.style.touchAction = 'pan-y pinch-zoom';
    on(window, 'pointerdown', onDown); for (const name of ['pointerup', 'pointercancel', 'blur']) on(window, name, onUp);
    on(window, 'pointermove', onMove, { passive: true }); on(document, 'pointerover', onOver, { passive: true });
    on(document, 'pointerdown', onTouch, { passive: true }); on(document, 'click', onClick);
    scheduleBlink();
  }
  wake();
  // Then everything the pointer can reach, then the full turn.
  const reach = [...views.values()].filter(v => Math.abs(v.yaw - baseYaw) <= options.maxYaw + 8 && Math.abs(v.pitch) <= 13);
  if (follow) {
    for (const v of reach) need(v, 2 + (Math.abs(v.yaw - baseYaw) + Math.abs(v.pitch)) / 100);
    pump();
    if (!navigator.connection?.saveData) idle = setTimeout(() => loadRing(6), 600);
  }
  return dispose;
}
