/* 중급닌자 필기시험 "컨닝 적발" 데모 · 실제 기록 재생
   2026-12-09 기록 4번 블록의 C(행렬식을 직접 푸는 구간)와 D(AI 안경 = 정답 음성을 듣고 고르는 구간)를
   C/D 토글로 번갈아 보여 준다. 영상과 데이터는 demo/tools/build_session.py 가 demo/session/ 에 만든다.
   더블클릭(file://)으로 열리도록 모듈이나 fetch 없이 일반 스크립트로 둔다. */
(function () {
  'use strict';

  /* ================= 규칙 =================
     화면과 무관한 순수 로직. Node에서 require 해서 확인할 수 있다. */
  const Engine = {
    initial(N, M, total) { return { N, M, total, verdicts: [], streak: 0, strikes: 0, landed: 0 }; },

    // 문제 하나의 판정을 반영한다. noload = 인지부하 없음(컨닝 의심).
    step(m, noload) {
      const rec = { v: noload ? 'noload' : 'load', caught: false, inCatch: false };
      m.verdicts.push(rec);
      if (!noload) { m.streak = 0; return rec; }
      m.streak += 1;
      if (m.streak >= m.N) {
        rec.caught = true;
        m.strikes += 1;
        m.verdicts.slice(-m.N).forEach((r) => { r.inCatch = true; });
      }
      return rec;
    },

    // 적발 연출에서 쿠나이가 꽂히는 순간: 연속 카운트를 비우고 적발 칸을 채운다.
    settle(m) { m.streak = 0; m.landed = m.strikes; },
    failed(m) { return m.strikes >= m.M; },

    // 판정 열(예: 'DDDD', D = 인지부하 없음)을 끝까지 적용한 결과. 확인용.
    replay(labels, N, M) {
      const m = Engine.initial(N, M, labels.length);
      for (const v of labels) {
        if (Engine.step(m, v === 'D').caught) {
          Engine.settle(m);
          if (Engine.failed(m)) return { result: 'fail', strikes: m.strikes, at: m.verdicts.length };
        }
      }
      return { result: 'pass', strikes: m.strikes, at: m.verdicts.length };
    },
  };

  if (typeof module === 'object' && module.exports) module.exports = Engine;
  if (typeof document === 'undefined') return;

  /* ================= 준비 ================= */
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const qs = new URLSearchParams(location.search);
  const num = (key, fallback) => (qs.has(key) && isFinite(+qs.get(key)) ? +qs.get(key) : fallback);
  const pick = (list) => list[Math.floor(Math.random() * list.length)];

  // 주소 파라미터: ?clip=C|D &speed=1|2 &auto &n &m &noimg
  // 확인용 정지 화면: ?scene=title|exam|caught|failed|passed (&t=밀리초)
  const SCENE = qs.get('scene');
  const DEBUG = SCENE !== null;
  const REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const S = window.SESSION || null;         // demo/session/1209_b4.js
  const CH = S ? S.meta.channels : ['Fz', 'C3', 'Cz', 'C4', 'Pz', 'PO7', 'Oz', 'PO8'];
  const SPAN = 6;                           // 뇌파 스트립에 보이는 시간(초)
  const MISSING = -32768;                   // 품질 플래그로 비운 샘플
  const VOICE_S = 2.6;                      // AI 안경 자막이 영상 위에 떠 있는 시간(실제 초, 배속과 무관)
  const SPEED_KEY = 'chunin-demo-speed';    // 고른 배속을 기억해 두는 localStorage 키
  // 그림 자리 → assets/naruto/ 안의 파일 이름 (.jpg, 없으면 .png)
  const ART = { proctor: 'proctor', eyes: 'proctor', verdict: 'verdict', hall: 'hall', cheat: 'cheat', working: 'working', invigilators: 'invigilators' };
  const CREDIT = '실제 기록 2026-12-09 · 4번 블록(학습에 쓰지 않은 평가 블록) · 판독: C/D 분류 후보';
  const CREDIT_ART = CREDIT + ' · 스틸 ©岸本斉史 スコット／集英社・テレビ東京・ぴえろ (수업 발표용 인용)';
  const STATE = { C: '직접 푸는 중', D: 'AI 안경 · 정답 듣는 중' };

  const SAY = {
    calm: ['제 힘으로 풀고 있군.', '좋다. 그대로 해라.', '뇌가 바쁘군. 정상이다.'],
    sus: ['…수상하군.', '답은 고르는데 고민이 없군.', '뇌가 너무 조용하다.'],
    last: ['한 번만 더다.', '다음 문제에서 보자.'],
  };
  const TELL = {
    load: ['감시관이 고개를 끄덕였다.', '제 머리로 푸는 뇌파다.', '정직한 뇌파다.'],
    noload: ['감시관이 기록부에 한 획을 그었다', '문제는 어려운데 뇌는 한가하다', '선택지를 보고도 뇌가 조용하다'],
  };

  const cfg = { N: num('n', 2), M: num('m', 2) };
  let clipKey = qs.get('clip') === 'D' ? 'D' : 'C';
  let rate = qs.has('speed') ? (num('speed', 1) === 2 ? 2 : 1) : storedRate();     // 영상 재생 배속: 1 또는 2
  let mdl = Engine.initial(cfg.N, cfg.M, 4);
  let marks = [];               // 문제별 판정 기록: Engine의 rec, 판정을 보류했으면 'skip'
  let phase = 'title';          // title | exam | catch | end
  let muted = false;
  let run = 0;                  // 실행 번호. 바뀌면 진행 중이던 흐름은 스스로 끝난다
  let cur = -1;                 // 지금 화면에 나온 문제 (0부터)
  let debugT = null;            // 확인용 정지 화면에서 고정한 영상 시각

  const stage = $('#stage'), shaker = $('#shaker');
  const videos = { C: $('#videoC'), D: $('#videoD') };
  const el = {
    hudQ: $('#hudQ'), hudTime: $('#hudTime'), clipBtns: $$('button[data-clip]'), speedBtns: $$('[data-speed-toggle]'), state: $('#stateText'),
    line: $('#proctorLine'), tally: $$('.tally path'), streakNow: $('#streakNow'), streakMax: $('#streakMax'),
    strikeNow: $('#strikeNow'), strikeMax: $('#strikeMax'), slots: $('#slots'),
    sheet: $('#sheet'), qNo: $('#qNo'), mat: [$('#c0'), $('#c1'), $('#c2'), $('#c3')],
    opt1: $('#opt1'), opt2: $('#opt2'), optSpans: [$('#o1'), $('#o2')], whisper: $('#whisper'), voiceKey: $('#voiceKey'),
    vstamp: $('#vstamp'), vstampMark: $('#vstamp i'), vstampText: $('#vstamp span'),
    cells: $$('.vcell'), gauge: $('#gauge'), gaugeVal: $('#gaugeVal'),
    canvas: $('#eeg'), log: $('#logLine'), credit: $('#credit'), ruleN: $('#ruleN'), ruleM: $('#ruleM'),
    model: $('#modelLine'), btnMute: $('#btnMute'),
    dim: $('#fxDim'), lines: $('#fxLines'), cutin: $('#fxCutin'), slam: $('#fxSlam'), slamBig: $('#slamBig'),
    slamSub: $('#slamSub'), brush: $('.fx-slam .brush'), fly: $('#flyKunai'), flash: $('#fxFlash'),
    end: $('#fxEnd'), endStampWrap: $('#endStampWrap'), endStamp: $('#endStamp'), endL1: $('#endL1'), endL2: $('#endL2'),
    endStats: $('#endStats'), endAgain: $('#endAgain'),
  };

  /* ================= 연출 시퀀서 =================
     기다림까지 전부 Web Animation으로 만든다. 그래서 "처음으로"는 살아 있는 애니메이션을
     모두 취소하는 것으로 끝나고, 기다리던 쪽은 AbortError를 받고 스스로 물러난다.
     영상 시각을 기다리는 untilVideo 도 실행 번호가 바뀌면 같은 AbortError로 끝난다. */
  const live = new Set();
  const ticker = document.createElement('i');
  ticker.hidden = true;
  document.body.appendChild(ticker);

  function track(a) {
    live.add(a);
    const drop = () => live.delete(a);
    a.finished.then(drop, drop);
    return a;
  }
  function animate(node, frames, opts) { return track(node.animate(frames, opts)); }
  function wait(ms) { return track(ticker.animate([{ opacity: 0 }, { opacity: 0 }], { duration: ms })).finished; }
  function cue(ms, fn) { wait(ms).then(fn, () => {}); }
  function stopAll() {
    run += 1;
    live.forEach((a) => a.cancel());
    live.clear();
    sfx.cut();
    delete stage.dataset.fx;
    Object.values(videos).forEach((v) => v.pause());
  }
  function seekAll(ms) {        // 확인용: 모든 애니메이션을 같은 시각에 세운다
    live.forEach((a) => { a.currentTime = ms; if (a.playState !== 'finished') a.pause(); });
  }
  const aborted = () => new DOMException('흐름이 취소됐다', 'AbortError');

  function stagePoint(node, fx, fy) {       // 무대 좌표계(1600×900)에서의 위치
    const r = node.getBoundingClientRect(), s = stage.getBoundingClientRect(), k = s.width / 1600;
    return { x: (r.left + r.width * fx - s.left) / k, y: (r.top + r.height * fy - s.top) / k };
  }
  function flash(peak, delay) {
    animate(el.flash, [{ opacity: peak }, { opacity: 0 }], { duration: 260, delay, easing: 'ease-out' });
  }
  function shake(px, ms, delay) {
    if (REDUCED) return;
    const frames = [];
    for (let i = 0; i < 9; i++) {
      const d = px * (1 - i / 9), s = i % 2 ? -1 : 1;
      frames.push({ transform: `translate(${(s * d).toFixed(1)}px, ${(d * (Math.random() - .5) * 1.4).toFixed(1)}px) rotate(${(s * d * .03).toFixed(2)}deg)` });
    }
    frames.push({ transform: 'none' });
    animate(shaker, frames, { duration: ms, delay, easing: 'linear' });
  }

  /* ================= 효과음 (전부 합성) ================= */
  const sfx = (() => {
    let ctx = null, master = null, bus = null, noiseBuf = null;

    function unlock() {       // 브라우저 정책: 첫 클릭이나 키 입력 뒤에만 소리를 낼 수 있다
      if (DEBUG) return;
      if (!ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return;
        ctx = new AC();
        const comp = ctx.createDynamicsCompressor();
        master = ctx.createGain();
        master.gain.value = muted ? 0 : .8;
        master.connect(comp);
        comp.connect(ctx.destination);
        noiseBuf = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
        const data = noiseBuf.getChannelData(0);
        for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
        bus = ctx.createGain();
        bus.connect(master);
      }
      if (ctx.state === 'suspended') ctx.resume();
    }
    function cut() {          // 진행 중이던 소리를 끊는다
      if (!ctx) return;
      const old = bus;
      old.gain.setTargetAtTime(0.0001, ctx.currentTime, .015);
      setTimeout(() => old.disconnect(), 300);
      bus = ctx.createGain();
      bus.connect(master);
    }
    function envelope(o) {
      const t = ctx.currentTime + (o.t || 0), a = o.a || .005, g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(o.peak, t + a);
      g.gain.exponentialRampToValueAtTime(0.0001, t + a + o.d);
      g.connect(bus);
      return { g, t, stop: t + a + o.d + .05 };
    }
    function tone(o) {
      if (!ctx) return;
      const e = envelope(o), osc = ctx.createOscillator();
      osc.type = o.type || 'sine';
      osc.frequency.setValueAtTime(o.f0, e.t);
      if (o.f1) osc.frequency.exponentialRampToValueAtTime(o.f1, e.t + (o.glide || o.d));
      osc.connect(e.g);
      osc.start(e.t);
      osc.stop(e.stop);
    }
    function noise(o) {
      if (!ctx) return;
      const e = envelope(o), src = ctx.createBufferSource(), filter = ctx.createBiquadFilter();
      src.buffer = noiseBuf;
      src.loop = true;
      filter.type = o.type || 'lowpass';
      filter.Q.value = o.Q || 1;
      filter.frequency.setValueAtTime(o.f0, e.t);
      if (o.f1) filter.frequency.exponentialRampToValueAtTime(o.f1, e.t + (o.a || .005) + o.d);
      src.connect(filter);
      filter.connect(e.g);
      src.start(e.t);
      src.stop(e.stop);
    }
    // 낮은 소리에는 노트북 스피커에서도 들리도록 한 옥타브 위 배음을 겹친다.
    function taiko(v, t) {
      tone({ t, f0: 150, f1: 55, glide: .12, d: .5, peak: .9 * v });
      tone({ t, type: 'triangle', f0: 225, f1: 85, glide: .12, d: .3, peak: .3 * v });
      noise({ t, f0: 1200, d: .05, peak: .5 * v });
    }
    return {
      unlock, cut, taiko,
      mute(on) { if (master) master.gain.value = on ? 0 : .8; },
      whoosh() { noise({ type: 'bandpass', Q: 1.2, f0: 300, f1: 2600, a: .1, d: .22, peak: .3 }); },
      thunk() {
        tone({ f0: 180, f1: 90, d: .14, peak: .8 });
        noise({ f0: 900, d: .03, peak: .6 });
        tone({ f0: 2100, d: .15, peak: .06 });
        tone({ f0: 3170, d: .12, peak: .04 });
      },
      tick() { tone({ type: 'triangle', f0: 880, f1: 660, d: .06, peak: .12 }); },
      brush() { noise({ type: 'bandpass', Q: .8, f0: 2400, f1: 900, a: .03, d: .16, peak: .2 }); },
      heart(v) {
        [0, .16].forEach((t) => {
          tone({ t, f0: 110, f1: 70, d: .09, peak: .5 * v });
          tone({ t, type: 'triangle', f0: 220, f1: 140, d: .09, peak: .15 * v });
        });
      },
      click() { tone({ type: 'square', f0: 520, d: .03, peak: .05 }); },
      start() {
        taiko(.6, 0);
        [392, 523, 659].forEach((f, i) => tone({ t: .12 + i * .13, type: 'triangle', f0: f, d: .26, peak: .16 }));
      },
      roll() { for (let i = 0; i < 8; i++) taiko(.22 + i * .05, i * .07); },
      chime() {
        [587, 659, 784, 880, 1175].forEach((f, i) => {
          tone({ t: i * .09, f0: f, d: .9, peak: .25 });
          tone({ t: i * .09, f0: f * 2, d: .5, peak: .08 });
        });
      },
      fail() {
        [0, .42, .84].forEach((t) => taiko(1, t));
        tone({ t: .84, type: 'sawtooth', f0: 110, f1: 98, a: .2, d: 2.2, peak: .08 });
      },
    };
  })();

  /* ================= 화면 그리기 ================= */
  const clip = () => S.clips[clipKey];
  const vid = () => videos[clipKey];
  const signed = (s) => (s > 0 ? '+' : s < 0 ? '−' : '') + Math.abs(s).toFixed(2);
  const minus = (v) => String(v).replace('-', '−');
  const mmss = (t) => String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(Math.floor(t % 60)).padStart(2, '0');
  function setText(node, text) { if (node.textContent !== text) node.textContent = text; }
  function say(text) { el.line.textContent = text; }
  function tell(text) { el.log.textContent = text; }

  function render() {
    const title = phase === 'title';
    stage.dataset.phase = phase;
    stage.dataset.clip = clipKey;
    stage.style.setProperty('--sus', (title ? 0 : Math.min(1, mdl.streak / mdl.N)).toFixed(2));
    el.clipBtns.forEach((b) => b.classList.toggle('on', b.dataset.clip === clipKey));
    el.speedBtns.forEach((b) => { $('b', b).textContent = rate + '배속'; b.classList.toggle('fast', rate === 2); });
    el.state.textContent = STATE[clipKey];

    el.tally.forEach((p, i) => { p.classList.toggle('on', i < mdl.streak); p.classList.toggle('off', i >= mdl.N); });
    el.streakNow.textContent = mdl.streak;
    el.streakMax.textContent = mdl.N;

    if (el.slots.children.length !== mdl.M) {
      el.slots.innerHTML = '';
      for (let i = 0; i < mdl.M; i++) {
        const slot = document.createElement('div');
        slot.className = 'kslot';
        slot.innerHTML = '<svg viewBox="0 0 220 44" aria-hidden="true"><use href="#kunai"/></svg>';
        el.slots.appendChild(slot);
      }
    }
    $$('.kslot', el.slots).forEach((slot, i) => slot.classList.toggle('stuck', i < mdl.landed));
    el.strikeNow.textContent = mdl.landed;
    el.strikeMax.textContent = mdl.M;

    let last = null;
    el.cells.forEach((cell, i) => {
      const rec = marks[i], tr = S ? clip().trials[i] : null;
      let cls = 'vcell';
      if (rec === 'skip') cls += ' skip';
      else if (rec) cls += ' ' + rec.v + (rec.inCatch ? ' catch' : '');
      else if (!title && i === cur) cls += ' now';
      cell.className = cls;
      $('i', cell).textContent = rec === 'skip' ? '–' : rec ? (rec.v === 'load' ? '○' : '✕') : '';
      $('small', cell).textContent = rec === 'skip' ? '판정 보류' : rec && tr ? signed(tr.score) : '';
      if (rec && rec !== 'skip' && tr) last = tr.score;
    });
    el.gauge.style.setProperty('--gon', last === null ? 0 : 1);
    if (last !== null) el.gauge.style.setProperty('--g', (50 + Math.max(-1, Math.min(1, last)) * 45).toFixed(1) + '%');
    el.gaugeVal.textContent = last === null ? '점수 –' : '점수 ' + signed(last);

    el.ruleN.textContent = cfg.N;
    el.ruleM.textContent = cfg.M;
    el.btnMute.classList.toggle('off', muted);
  }

  // 지금 영상 시각에 맞춰 시험지, AI 안경 자막, 상단 표시를 맞춘다. 매 화면 갱신마다 부른다.
  let step = '', voiceOn = false, whisperOn = false;
  function sync(t) {
    const trials = clip().trials, title = phase === 'title';
    let i = -1;
    for (let k = 0; k < trials.length; k++) if (t >= trials[k].matrix - .05) i = k;
    if (i !== cur) { cur = i; showProblem(i); render(); }
    const tr = trials[i];
    const s = !tr || title ? 'idle' : t < tr.choice ? 'matrix' : t < tr.fixation ? 'choice' : 'fix';
    if (s !== step) { step = s; el.sheet.dataset.step = s; }
    const heard = !!(tr && !title && tr.voice !== null && t >= tr.voice);
    const v = heard && t < tr.voice + VOICE_S * rate, w = heard && t < tr.fixation;     // t는 영상 시각이라 배속을 곱한다
    if (v !== voiceOn) { voiceOn = v; stage.classList.toggle('voice-on', v); }
    if (w !== whisperOn) { whisperOn = w; el.sheet.classList.toggle('whisper-on', w); }
    setText(el.hudQ, title ? '–' : `${Math.max(1, i + 1)} / ${trials.length}`);
    setText(el.hudTime, mmss(t));
  }

  function showProblem(i) {
    const tr = clip().trials[i];
    el.qNo.textContent = tr ? tr.n : '–';
    if (!tr) return;
    const p = tr.problem, key = p.correct_key === 1 ? '①' : '②';
    [p.a, p.b, p.c, p.d].forEach((v, k) => { el.mat[k].textContent = minus(v); });
    el.opt1.textContent = minus(p.opt1);
    el.opt2.textContent = minus(p.opt2);
    el.whisper.textContent = '정답은 ' + key;
    el.voiceKey.textContent = key;
    el.optSpans.forEach((o, k) => o.classList.toggle('pick', k + 1 === p.correct_key));
  }

  /* ================= 실제 뇌파 =================
     build_session.py 가 화면용으로 거른 8채널(125 Hz, 0.1 µV 단위 정수)을 영상 시각에 맞춰 그린다.
     판독기가 보는 구간(선택지가 뜨기 전 2.2초, 뜬 뒤 2.2초)을 겹쳐 보여 준다. */
  const view = { ctx: null, w: 0, h: 0 };

  function decode(b64) {
    const bin = atob(b64), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Int16Array(bytes.buffer);
  }

  function drawEEG(t) {
    const c = view.ctx, w = view.w, h = view.h;
    if (!c) return;
    const e = clip().eeg, trials = clip().trials, win = S.meta.window;
    const L = 92, R = w - 14, pw = R - L, top = 8, bottom = h - 34, rowH = (bottom - top) / CH.length;
    const t0 = t - SPAN, xOf = (s) => L + (s - t0) / SPAN * pw;
    c.clearRect(0, 0, w, h);
    c.save();
    c.beginPath();
    c.rect(L, 0, R - L, h);
    c.clip();

    const band = (a, b, color, label, ink) => {        // 판독기가 비교하는 구간. 이름은 파형 아래 시간축 줄에 쓴다
      const x0 = Math.max(L, xOf(a)), x1 = Math.min(R, xOf(b));
      if (x1 <= x0) return;
      c.fillStyle = color;
      c.fillRect(x0, top, x1 - x0, bottom - top);
      c.fillRect(x0, bottom + 2, x1 - x0, 4);
      if (x1 - x0 < 90) return;
      c.fillStyle = ink;
      c.font = '700 20px "Noto Sans KR", sans-serif';
      c.textAlign = 'center';
      c.textBaseline = 'top';
      c.fillText(label, (x0 + x1) / 2, bottom + 8);
    };
    c.font = '600 21px "Noto Sans KR", sans-serif';
    trials.forEach((tr, i) => {
      if (tr.matrix <= t && tr.matrix >= t0 - 1) {         // 문제 제시
        const x = xOf(tr.matrix);
        c.strokeStyle = 'rgba(229, 237, 244, .35)';
        c.lineWidth = 2;
        c.beginPath(); c.moveTo(x, top); c.lineTo(x, bottom); c.stroke();
        c.fillStyle = 'rgba(229, 237, 244, .7)';
        c.textAlign = 'left'; c.textBaseline = 'top';
        c.fillText(`문제 ${tr.n}`, x + 8, top + 2);
      }
      if (tr.choice > t || tr.choice + win.post[1] < t0) return;
      band(tr.choice + win.pre[0], tr.choice + win.pre[1], 'rgba(120, 170, 255, .26)', '선택지 전', '#a9c6ff');
      band(tr.choice + win.post[0], Math.min(t, tr.choice + win.post[1]), 'rgba(255, 195, 139, .3)', '선택지 후', '#ffc38b');
      const x = xOf(tr.choice);                              // 선택지가 뜬 순간
      c.strokeStyle = '#ffc38b';
      c.lineWidth = 2.5;
      c.setLineDash([10, 8]);
      c.beginPath(); c.moveTo(x, top); c.lineTo(x, bottom); c.stroke();
      c.setLineDash([]);
      c.fillStyle = '#ffc38b';
      c.textAlign = 'left'; c.textBaseline = 'top';
      c.fillText('선택지', x + 8, top + 28);
      const rec = marks[i];
      if (rec && rec !== 'skip' && tr.verdict <= t) {      // 판정
        const xv = xOf(tr.verdict), color = rec.v === 'load' ? '#63dfc7' : '#ff7a5c';
        c.strokeStyle = color;
        c.lineWidth = 3;
        c.beginPath(); c.moveTo(xv, top); c.lineTo(xv, bottom); c.stroke();
        c.fillStyle = color;
        c.font = '700 40px "Yuji Boku", serif';
        c.textAlign = 'right';
        c.fillText(rec.v === 'load' ? '○' : '✕', xv - 8, top + 2);
        c.font = '600 21px "Noto Sans KR", sans-serif';
      }
    });

    c.lineWidth = 2.2;
    c.lineJoin = 'round';
    c.strokeStyle = '#63dfc7';
    const n = e.rows[0].length;
    const k0 = Math.max(0, Math.ceil((t0 - e.t0) / e.dt)), k1 = Math.min(n - 1, Math.floor((t - e.t0) / e.dt));
    for (let ch = 0; ch < CH.length; ch++) {
      const y0 = top + rowH * (ch + .5), row = e.rows[ch], gain = rowH * .46 * e.unit / e.span[ch], lim = rowH * .52;
      c.beginPath();
      let pen = false;
      for (let k = k0; k <= k1; k++) {
        const v = row[k];
        if (v === MISSING) { pen = false; continue; }
        const x = xOf(e.t0 + k * e.dt), y = y0 - Math.max(-lim, Math.min(lim, v * gain));
        if (pen) c.lineTo(x, y); else { c.moveTo(x, y); pen = true; }
      }
      c.stroke();
    }
    c.restore();

    c.fillStyle = '#9dafbf';
    c.font = '600 22px "Noto Sans KR", sans-serif';
    c.textAlign = 'left';
    c.textBaseline = 'middle';
    CH.forEach((name, ch) => c.fillText(name, 16, top + rowH * (ch + .5)));
    c.fillStyle = '#6f8394';
    c.font = '500 19px "Noto Sans KR", sans-serif';
    c.textBaseline = 'alphabetic';
    c.fillText('−6초', 16, h - 9);
    c.textAlign = 'right';
    c.fillText('지금', w - 16, h - 9);
  }

  /* ================= 시험 진행 ================= */
  async function playVideo(v) {
    v.muted = muted;
    v.playbackRate = rate;
    try {
      await v.play();
    } catch (err) {
      if (!err || err.name !== 'NotAllowedError') throw err;
      v.muted = true;       // 사용자 입력 없이 시작한 경우(?auto): 소리 없이라도 재생한다
      await v.play();
      tell('소리 없이 재생 중. M을 누르면 소리가 켜진다.');
    }
  }

  // 영상이 t초에 이를 때까지 기다린다. 실행 번호가 바뀌면 AbortError로 끝난다.
  function untilVideo(v, t) {
    const my = run;
    return new Promise((resolve, reject) => {
      (function check() {
        if (my !== run) reject(aborted());
        else if (v.currentTime >= t || v.ended) resolve();
        else requestAnimationFrame(check);
      })();
    });
  }

  function showVerdict(rec, tr) {
    const load = rec.v === 'load', s = signed(tr.score);
    el.vstamp.className = 'vstamp ' + rec.v;
    el.vstampMark.textContent = load ? '○' : '✕';
    el.vstampText.textContent = load ? '인지부하 감지' : '인지부하 없음';
    if (load) {
      say(pick(SAY.calm));
      tell(`문제 ${tr.n} · 점수 ${s} → 인지부하 감지. ${pick(TELL.load)}`);
    } else if (rec.caught) {
      say('거기, 07번!');
      tell(`문제 ${tr.n} · 점수 ${s} → 인지부하 없는 문제가 ${mdl.N}번 이어졌다. 컨닝 적발 ${mdl.strikes}/${mdl.M}!`);
    } else {
      say(mdl.streak >= mdl.N - 1 ? pick(SAY.last) : pick(SAY.sus));
      tell(`문제 ${tr.n} · 점수 ${s} → 인지부하 없음. ${pick(TELL.noload)} (${mdl.streak}/${mdl.N})`);
    }
    render();
  }

  function playVerdict(rec, i) {
    const vis = 'visible';
    animate(el.vstamp, [
      { opacity: 0, transform: 'scale(2.4) rotate(-24deg)', visibility: vis, easing: 'cubic-bezier(.3,1.5,.5,1)' },
      { opacity: 1, transform: 'rotate(-8deg)', offset: .12 },
      { opacity: 1, transform: 'rotate(-8deg)', offset: .8 },
      { opacity: 0, transform: 'rotate(-8deg)', visibility: vis },
    ], { duration: rec.caught ? 800 : 1900 });
    const cell = el.cells[i];
    if (cell) animate(cell, [{ transform: 'scale(1.3)' }, { transform: 'none' }], { duration: 240, easing: 'ease-out' });
    if (rec.v === 'noload') {
      const stroke = el.tally[mdl.streak - 1];       // 기록부에 二 자의 한 획을 긋는다
      if (stroke) {
        const len = stroke.getTotalLength();
        animate(stroke, [{ strokeDasharray: len, strokeDashoffset: len }, { strokeDasharray: len, strokeDashoffset: 0 }],
          { duration: 240, easing: 'ease-out' });
      }
      sfx.brush();
      if (!rec.caught) sfx.heart(Math.min(1, mdl.streak / mdl.N));
    } else {
      sfx.tick();
    }
    return wait(rec.caught ? 420 : 600);
  }

  // 컨닝 적발: 북 → 집중선 → 컷인 → 글씨 → 쿠나이. 모든 트랙을 처음에 한꺼번에 건다.
  function playCatch() {
    const k = mdl.strikes, T = 2250, FLY = 320, vis = 'visible';   // T: 컷인이 걷히는 시각(ms), FLY: 쿠나이 비행 시간
    const land = T + 60 + FLY;                              // 쿠나이가 꽂히는 시각
    phase = 'catch';
    stage.dataset.phase = phase;
    stage.dataset.fx = 'catch';
    el.slamSub.textContent = `『AI 안경의 술』 간파 · ${k}회째`;

    throwKunai(k - 1, T + 60, FLY);       // 흔들리기 전에 위치를 잰다

    sfx.taiko(1, 0);
    flash(.85, 0);
    shake(14, 420, 0);
    animate(el.dim, [{ opacity: 0, visibility: vis }, { opacity: 1, offset: .07 }, { opacity: 1, offset: .9 }, { opacity: 0, visibility: vis }],
      { duration: T });
    animate(el.lines, [{ opacity: 0, visibility: vis }, { opacity: 1, offset: .05 }, { opacity: 1, offset: .9 }, { opacity: 0, visibility: vis }],
      { duration: T - 60, delay: 60 });

    cue(100, () => sfx.whoosh());
    animate(el.cutin, [
      { transform: 'translateX(104%)', visibility: vis, easing: 'cubic-bezier(.15,.85,.25,1)' },
      { transform: 'translateX(0)', offset: .11 },
      { transform: 'translateX(-1.5%)', offset: .88, easing: 'cubic-bezier(.6,0,.9,.4)' },
      { transform: 'translateX(-104%)', visibility: vis },
    ], { duration: T - 100, delay: 100 });

    const back = { fill: 'backwards' };
    animate(el.slam, [{ opacity: 1, visibility: vis }, { opacity: 1, offset: .9 }, { opacity: 0, visibility: vis }],
      { duration: T - 400, delay: 400 });
    animate(el.brush, [{ transform: 'rotate(-5deg) skewX(-12deg) scaleX(0)' }, { transform: 'rotate(-5deg) skewX(-12deg) scaleX(1)' }],
      { duration: 170, delay: 400, easing: 'ease-out', ...back });
    animate(el.slamBig, [{ transform: 'rotate(-16deg) scale(3.2)', opacity: 0 }, { transform: 'rotate(-5deg) scale(1)', opacity: 1 }],
      { duration: 190, delay: 430, easing: 'cubic-bezier(.3,1.5,.5,1)', ...back });
    animate(el.slamSub, [{ transform: 'rotate(-5deg) translateY(26px)', opacity: 0 }, { transform: 'rotate(-5deg)', opacity: 1 }],
      { duration: 260, delay: 680, ...back });
    cue(430, () => sfx.taiko(.9, 0));
    shake(10, 320, 430);

    cue(land, () => { Engine.settle(mdl); sfx.thunk(); say(k >= mdl.M ? '…끝이다.' : '다음은 없다.'); render(); });
    shake(8, 260, land);
    cue(land + 40, () => { delete stage.dataset.fx; });
    return wait(land + 520);
  }

  function throwKunai(i, delay, dur) {
    const slot = el.slots.children[i];
    if (!slot) return;
    const to = stagePoint(slot, .5, .86), from = { x: to.x - 210, y: -30 };       // 무대 바로 위에서 비스듬히 내리꽂힌다
    const deg = Math.atan2(to.y - from.y, to.x - from.x) * 180 / Math.PI;
    const at = (p) => `translate(${(p.x - 300).toFixed(1)}px, ${(p.y - 30).toFixed(1)}px) rotate(${deg.toFixed(1)}deg)`;
    cue(delay, () => sfx.whoosh());
    animate(el.fly, [{ transform: at(from), visibility: 'visible' }, { transform: at(to), visibility: 'visible' }],
      { duration: dur, delay, easing: 'cubic-bezier(.35,0,.75,.6)' });
    animate($('svg', slot), ['rotate(70deg)', 'rotate(94deg)', 'rotate(82deg)', 'rotate(88deg)', 'rotate(86deg)'].map((transform) => ({ transform })),
      { duration: 460, delay: delay + dur, easing: 'ease-out' });
  }

  // 결과 화면. 상태를 먼저 확정해 그려 두고, 요소들은 "들어오는" 애니메이션만 건다.
  function playEnd(kind) {
    const fail = kind === 'fail', back = { fill: 'backwards' };
    const decided = marks.filter((r) => r && r !== 'skip');
    const noload = decided.filter((r) => r.v === 'noload').length;
    phase = 'end';
    vid().pause();
    stage.dataset.end = kind;
    el.endStamp.textContent = fail ? '失格' : '合格';
    el.endL1.textContent = fail ? '수험번호 07번, 실격!' : '…제1시험, 통과다.';
    el.endL2.textContent = fail ? `컨닝 ${mdl.strikes}회 적발. 뇌파는 거짓말을 못 한다.`
      : mdl.strikes ? `적발 ${mdl.strikes}회. 아슬아슬했다, 07번.` : '적발 0회. 끝까지 제 머리로 풀었다.';
    el.endStats.textContent = `판독한 문제 ${decided.length}개 · 인지부하 없음 ${noload}개 · 적발 ${mdl.strikes}회`;
    say(fail ? '07번, 실격!' : '…통과다.');
    tell(fail ? `컨닝 ${mdl.strikes}회 적발. 수험번호 07번, 실격.` : '제1시험 종료. 수험번호 07번, 통과.');
    render();

    animate(el.end, [{ opacity: 0 }, { opacity: 1 }], { duration: 300 });
    if (fail) sfx.fail(); else sfx.roll();

    animate(el.endStampWrap, [
      { transform: 'translate(-50%, -50%) rotate(-22deg) scale(3.4)', opacity: 0 },
      { transform: 'translate(-50%, -50%) rotate(-9deg) scale(1)', opacity: 1 },
    ], { duration: 210, delay: 1100, easing: 'cubic-bezier(.3,1.4,.5,1)', ...back });
    cue(1100, () => { if (fail) sfx.taiko(1, 0); else sfx.chime(); });
    shake(fail ? 22 : 8, 520, 1120);
    flash(fail ? .5 : .3, 1120);

    animate(el.endL1, [{ transform: 'translateX(-90px)', opacity: 0 }, { transform: 'none', opacity: 1 }], { duration: 260, delay: 1800, ...back });
    if (fail) cue(1800, () => sfx.taiko(.7, 0));
    animate(el.endL2, [{ opacity: 0 }, { opacity: 1 }], { duration: 400, delay: 2500, ...back });
    animate(el.endStats, [{ opacity: 0 }, { opacity: .8 }], { duration: 400, delay: 3100, ...back });
    animate(el.endAgain, [{ opacity: 0 }, { opacity: 1 }], { duration: 400, delay: 3400, ...back });
    return wait(3800);
  }

  async function exam(my) {
    const v = vid(), trials = clip().trials;
    try {
      await playVideo(v);
      for (let i = 0; i < trials.length; i++) {
        const tr = trials[i];
        await untilVideo(v, tr.verdict);
        if (!tr.label) {                // 뇌파 품질 때문에 판독기가 판정을 보류한 문제
          marks[i] = 'skip';
          tell(`문제 ${tr.n} · 뇌파 품질이 나빠 판정을 보류했다.`);
          render();
          continue;
        }
        const rec = Engine.step(mdl, tr.label === 'D');
        marks[i] = rec;
        showVerdict(rec, tr);
        await playVerdict(rec, i);
        if (rec.caught) {
          v.pause();                    // 적발 연출 동안 영상과 뇌파가 멈춘다
          await playCatch();
          if (Engine.failed(mdl)) { await playEnd('fail'); return; }
          if (my !== run) return;
          phase = 'exam';
          render();
          await playVideo(v);
        }
      }
      await wait(1600);
      await playEnd('pass');
    } catch (err) {
      if (!err || err.name !== 'AbortError') throw err;       // "처음으로"나 토글로 취소된 흐름은 조용히 끝낸다
    }
  }

  function resetRun() {
    mdl = Engine.initial(cfg.N, cfg.M, S ? clip().trials.length : 4);
    marks = [];
    cur = -1;
    delete stage.dataset.end;
    el.vstamp.className = 'vstamp';
  }

  function startExam() {
    if (!S) return;
    stopAll();
    resetRun();
    phase = 'exam';
    debugT = null;
    vid().currentTime = 0;
    say('시작.');
    tell(clipKey === 'C' ? '시험 시작. 수험자는 행렬식을 머릿속으로 계산해 답을 고른다.'
      : '시험 시작. 수험자는 AI 안경이 불러 주는 정답을 듣고 고른다.');
    sfx.start();
    render();
    exam(run);
  }

  function toTitle() {
    stopAll();
    resetRun();
    phase = 'title';
    debugT = null;
    Object.values(videos).forEach((v) => { v.currentTime = 0; });
    say('…');
    tell(S ? '시험관이 교실에 들어섰다.' : '세션 파일이 없다. demo/tools/build_session.py 를 먼저 실행한다.');
    render();
  }

  // C/D 토글. 시작 화면에서는 고르기만 하고, 시험 중이나 결과 화면에서는 그 구간을 처음부터 다시 재생한다.
  function setClip(key) {
    if (!S || !S.clips[key]) return;
    if (key === clipKey && phase === 'title') return;
    const was = phase;
    stopAll();
    clipKey = key;
    sfx.click();
    if (was === 'title') { resetRun(); render(); } else startExam();
  }

  function frame() {
    requestAnimationFrame(frame);
    if (!S) return;
    const t = debugT !== null ? debugT : vid().currentTime;
    sync(t);
    drawEEG(t);
  }

  /* ================= 스틸 이미지 =================
     자체 제작 그림이 기본이다. assets/naruto/ 에서 파일이 읽히면 그때 스틸로 덮는다. */
  function loadArt() {
    if (qs.has('noimg')) return;
    $$('.slot[data-slot]').forEach((slot) => {
      const base = 'assets/naruto/' + ART[slot.dataset.slot];
      const probe = new Image();
      let triedPng = false;
      probe.onload = () => {
        $('img', slot).src = probe.src;
        slot.classList.add('has-art');
        el.credit.textContent = CREDIT_ART;
      };
      probe.onerror = () => { if (!triedPng) { triedPng = true; probe.src = base + '.png'; } };
      probe.src = base + '.jpg';
    });
  }

  /* ================= 입력 ================= */
  // 1배속/2배속. 판정·시험지·뇌파는 영상 시각을 따르므로 함께 빨라지고, 적발·결과 연출은 원래 속도 그대로다.
  // 재생 중에 바꿔도 멈추지 않고 그 자리에서 속도만 바뀐다. 고른 값은 다음에 열 때도 쓴다.
  function setSpeed(next) {
    rate = next === 2 ? 2 : 1;
    Object.values(videos).forEach((v) => { v.defaultPlaybackRate = rate; v.playbackRate = rate; });
    try { localStorage.setItem(SPEED_KEY, String(rate)); } catch (err) { /* 저장이 막힌 브라우저에서는 이번에만 쓴다 */ }
    render();
  }
  function storedRate() {
    try { return localStorage.getItem(SPEED_KEY) === '2' ? 2 : 1; } catch (err) { return 1; }
  }
  function toggleMute() {
    muted = !muted;
    sfx.mute(muted);
    Object.values(videos).forEach((v) => { v.muted = muted; });
    render();
  }
  function toggleFull() {
    if (document.fullscreenElement) document.exitFullscreen();
    else if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(() => {});
  }
  function fit() { stage.style.setProperty('--k', Math.min(window.innerWidth / 1600, window.innerHeight / 900)); }

  // e.code를 쓴다: 한글 입력 상태에서도 같은 키로 동작한다.
  window.addEventListener('keydown', (e) => {
    if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
    sfx.unlock();
    switch (e.code) {
      case 'Space': e.preventDefault(); setClip(clipKey === 'C' ? 'D' : 'C'); break;
      case 'KeyC': setClip('C'); break;
      case 'KeyD': setClip('D'); break;
      case 'KeyS': setSpeed(rate === 2 ? 1 : 2); sfx.click(); break;
      case 'Digit1': case 'Numpad1': setSpeed(1); break;
      case 'Digit2': case 'Numpad2': setSpeed(2); break;
      case 'Enter': case 'NumpadEnter': e.preventDefault(); if (phase === 'title' || phase === 'end') startExam(); break;
      case 'KeyR': toTitle(); break;
      case 'KeyM': toggleMute(); break;
      case 'KeyF': toggleFull(); break;
      default:
    }
  });
  // 누른 버튼에 포커스가 남으면 Space가 그 버튼을 다시 누르므로, 누를 때마다 포커스를 뗀다.
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    btn.blur();
    sfx.unlock();
    if (btn.id === 'btnStart') startExam();
    else if (btn.id === 'btnReset') toTitle();
    else if (btn.id === 'btnMute') toggleMute();
    else if (btn.id === 'btnFull') toggleFull();
    else if (btn.hasAttribute('data-speed-toggle')) { setSpeed(rate === 2 ? 1 : 2); sfx.click(); }
    else if (btn.dataset.clip) setClip(btn.dataset.clip);
  });
  el.end.addEventListener('click', () => { if (phase === 'end') { sfx.unlock(); startExam(); } });
  window.addEventListener('resize', fit);
  ['dragover', 'drop'].forEach((type) => window.addEventListener(type, (e) => e.preventDefault()));      // 파일을 떨어뜨려도 페이지가 바뀌지 않게

  /* ================= 확인용 정지 화면 ================= */
  function seekVideo(v, t) {
    return Promise.race([
      new Promise((resolve) => { v.addEventListener('seeked', resolve, { once: true }); v.currentTime = t; }),
      new Promise((resolve) => { setTimeout(resolve, 4000); }),
    ]);
  }

  async function debugScene() {
    if (SCENE === 'title' || !S) return;
    const seek = num('t', null);
    stopAll();
    if (!qs.has('clip')) clipKey = SCENE === 'passed' ? 'C' : 'D';
    resetRun();
    Object.values(videos).forEach((v) => { v.muted = true; });
    const trials = clip().trials;
    const feed = (n, settleLast) => {
      let last = null;
      for (let i = 0; i < n; i++) {
        last = Engine.step(mdl, trials[i].label === 'D');
        marks[i] = last;
        if (last.caught && (settleLast || i < n - 1)) Engine.settle(mdl);
      }
      return last;
    };
    phase = 'exam';
    if (SCENE === 'exam') {             // 2번 문제의 선택지가 뜬 뒤, 판정 직전
      feed(1, true);
      debugT = trials[1].verdict - .5;
      await seekVideo(vid(), debugT);
      render();
    } else if (SCENE === 'caught') {    // 2번 문제에서 적발되는 순간
      const rec = feed(2, false);
      debugT = trials[1].verdict + .05;
      await seekVideo(vid(), debugT);
      showVerdict(rec, trials[1]);
      playCatch();
      seekAll(seek === null ? 1500 : seek);
    } else if (SCENE === 'failed' || SCENE === 'passed') {
      feed(trials.length, true);
      debugT = trials[trials.length - 1].verdict + .1;
      await seekVideo(vid(), debugT);
      playEnd(SCENE === 'failed' ? 'fail' : 'pass');
      seekAll(seek === null ? 60000 : seek);
    }
  }

  /* ================= 시작 ================= */
  if (S) {
    Object.values(S.clips).forEach((c) => { c.eeg.rows = c.eeg.data.map(decode); });
    Object.entries(videos).forEach(([key, v]) => { v.src = S.clips[key].video; });
    const [right, total] = S.meta.heldout['1209'];
    el.model.textContent = `판독기: 선택지 전후 뇌파 3가지 특징 → 로지스틱 회귀 · 이 블록은 학습에 쓰지 않았다 (${right}/${total} 적중)`;
  } else {
    stage.classList.add('no-session');
  }
  el.credit.textContent = CREDIT;
  fit();
  view.w = el.canvas.width = Math.max(2, el.canvas.clientWidth * 2);
  view.h = el.canvas.height = Math.max(2, el.canvas.clientHeight * 2);
  view.ctx = el.canvas.getContext('2d');
  toTitle();
  setSpeed(rate);
  loadArt();
  if (DEBUG) debugScene();
  else if (qs.has('auto')) startExam();       // ?clip=D&auto 처럼 열면 시작 화면 없이 바로 재생한다
  requestAnimationFrame(frame);
})();
