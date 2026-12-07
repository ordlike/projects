/* 중급닌자 필기시험 "컨닝 적발" 데모 · 룩앤필 프로토타입
   더블클릭(file://)으로 열리도록 모듈이나 fetch 없이 일반 스크립트 하나로 둔다. */
(function () {
  'use strict';

  /* ================= 규칙 =================
     화면과 무관한 순수 로직. Node에서 require 해서 확인할 수 있다. */
  const Engine = {
    initial(N, M, total) { return { N, M, total, verdicts: [], streak: 0, strikes: 0, landed: 0 }; },

    // 창 하나의 판정을 반영한다. noload = 인지부하 없음(컨닝 의심).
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
    done(m) { return m.verdicts.length >= m.total; },

    // 가짜 시나리오. '1' = 인지부하 없음. N, M을 바꿔도 의도한 결말이 나오도록 만든다.
    script(kind, N, M) {
      const ones = (n) => '1'.repeat(Math.max(0, n));
      if (kind === 'honest') return '0001000000100000';                    // 한 번씩만 삐끗한다: 적발 0회, 합격
      if (kind === 'sneaky') return '0' + (ones(N) + '0').repeat(Math.max(0, M - 1)) + ones(N - 1) + '0';   // M-1회 적발, 아슬아슬하게 합격
      if (kind === 'blatant') return '00' + ones(N * M);                   // M회 적발, 실격
      return null;
    },

    simulate(kind, N, M) {
      const bits = Engine.script(kind, N, M);
      const m = Engine.initial(N, M, bits.length);
      for (const b of bits) {
        if (Engine.step(m, b === '1').caught) {
          Engine.settle(m);
          if (Engine.failed(m)) return { result: 'fail', strikes: m.strikes, windows: m.verdicts.length };
        }
      }
      return { result: 'pass', strikes: m.strikes, windows: m.verdicts.length };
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

  // 주소 파라미터: ?src=manual|honest|sneaky|blatant &auto &n &m &w(창 길이, 초) &acc &noimg
  // 확인용 정지 화면: ?scene=title|exam|caught|failed|passed (&t=밀리초)
  const SCENE = qs.get('scene');
  const DEBUG = SCENE !== null;
  const REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const MANUAL_TOTAL = 30;      // 수동 조작일 때의 문항 수
  const GRID = 30;              // 판독 기록 칸 수
  const RING_C = 2 * Math.PI * 46;
  const MODES = { manual: '수동 조작', honest: '정직한 수험자', sneaky: '가끔 컨닝', blatant: '대놓고 컨닝' };
  const MODE_KEYS = Object.keys(MODES);
  const STEPS = { N: [2, 3, 4, 5], M: [1, 2, 3, 4, 5], winSec: [1, 1.5, 2, 3, 4], acc: [70, 80, 90, 100] };
  // 그림 자리 → assets/naruto/ 안의 파일 이름 (.jpg, 없으면 .png)
  const ART = { proctor: 'proctor', eyes: 'proctor', examinee: 'examinee', sentinels: 'sentinels', verdict: 'verdict',
                hall: 'hall', cheat: 'cheat', working: 'working', invigilators: 'invigilators' };
  const CREDIT = '룩앤필 프로토타입 · 가짜 데이터로 구동';
  const CREDIT_ART = CREDIT + ' · 스틸 ©岸本斉史 スコット／集英社・テレビ東京・ぴえろ (수업 발표용 인용)';

  const SAY = {
    calm: ['…', '제 힘으로 풀고 있군.', '좋다. 그대로 해라.', '뇌가 바쁘군. 정상이다.'],
    hmm: ['흠.', '방금 그 문제, 유난히 편안하군.', '어려운 문제인데 뇌가 한가하다?'],
    sus: ['…수상하군.', '뇌가 너무 조용하다.', '답은 나오는데 고민이 없군.'],
    last: ['한 번만 더다.', '다음 창에서 보자.'],
  };
  const TELL = {
    load: ['인지부하 감지. 감시관이 고개를 끄덕였다.', '세타파가 살아 있다. 제 머리로 푸는 중.', '정직한 뇌파다.'],
    noload: ['인지부하 없음. 감시관이 기록부에 한 획을 그었다', '문제는 어려운데 뇌는 한가하다', '알파파만 넘실댄다'],
  };

  const cfg = {
    N: num('n', 3), M: num('m', 5), winSec: num('w', 2), acc: num('acc', 100),
    mode: MODES[qs.get('src')] ? qs.get('src') : 'manual',
  };

  let mdl = Engine.initial(cfg.N, cfg.M, MANUAL_TOTAL);
  let script = null;            // 시나리오 비트열. 수동 조작이면 null
  let phase = 'title';          // title | exam | catch | end
  let glasses = false;          // AI 안경 = 인지부하 없음
  let muted = false;
  let problem = null;
  let run = 0;                  // 실행 번호. 바뀌면 진행 중이던 흐름은 스스로 끝난다
  let winAnim = null;           // 판독 링의 애니메이션이 곧 창 타이머다
  let startedAt = 0, endedAt = 0;

  const stage = $('#stage'), shaker = $('#shaker');
  const el = {
    hudQ: $('#hudQ'), hudMode: $('#hudMode'), hudTime: $('#hudTime'),
    line: $('#proctorLine'), tally: $$('.tally path'), streakNow: $('#streakNow'), streakMax: $('#streakMax'),
    wear: $('#wearState'), qNo: $('#qNo'), cells: [$('#c0'), $('#c1'), $('#c2'), $('#c3')],
    opt1: $('#opt1'), opt2: $('#opt2'), work: [$('#w0'), $('#w1'), $('#w2')], whisper: $('#whisper'),
    canvas: $('#eeg'), ringBar: $('#ringBar'), ringMark: $('#ringMark'), vtext: $('#verdictText'),
    barTheta: $('#barTheta'), barAlpha: $('#barAlpha'),
    glassesBtn: $('#glassesBtn'), glassesLabel: $('#glassesLabel'), hint: $('#hint'),
    strikeNow: $('#strikeNow'), strikeMax: $('#strikeMax'), slots: $('#slots'), points: $('#points'),
    grid: $('#logGrid'), log: $('#logLine'), credit: $('#credit'), ruleN: $('#ruleN'), ruleM: $('#ruleM'),
    btnMute: $('#btnMute'),
    dim: $('#fxDim'), lines: $('#fxLines'), cutin: $('#fxCutin'), slam: $('#fxSlam'), slamBig: $('#slamBig'),
    slamSub: $('#slamSub'), brush: $('.fx-slam .brush'), fly: $('#flyKunai'), flash: $('#fxFlash'),
    end: $('#fxEnd'), endStampWrap: $('#endStampWrap'), endStamp: $('#endStamp'), endL1: $('#endL1'), endL2: $('#endL2'),
    mate1: $('#mate1'), mate2: $('#mate2'), endStats: $('#endStats'), endAgain: $('#endAgain'),
  };

  /* ================= 연출 시퀀서 =================
     기다림까지 전부 Web Animation으로 만든다. 그래서 "처음으로"는 살아 있는 애니메이션을
     모두 취소하는 것으로 끝나고, 기다리던 쪽은 AbortError를 받고 스스로 물러난다. */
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
  }
  function seekAll(ms) {        // 확인용: 모든 애니메이션을 같은 시각에 세운다
    live.forEach((a) => { a.currentTime = ms; if (a.playState !== 'finished') a.pause(); });
  }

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
  function say(text) { el.line.textContent = text; }
  function tell(text) { el.log.textContent = text; }

  const rnd = (a, b) => a + Math.floor(Math.random() * (b - a + 1));
  function makeProblem() {      // 실제 과제와 같은 형식: 2×2 행렬식, 선지 둘
    for (;;) {
      const p = rnd(12, 48), q = rnd(12, 48), a = rnd(2, 9), b = rnd(2, 9);
      if (p % 10 === 0 || q % 10 === 0 || a === b) continue;
      const det = p * q - a * b, wrong = det + (Math.random() < .5 ? 10 : -10);
      if (det < 100 || det > 999 || wrong < 100 || wrong > 999) continue;
      const key = Math.random() < .5 ? 1 : 2;
      return {
        cells: [p, a, b, q], key, options: key === 1 ? [det, wrong] : [wrong, det],
        work: [`${p}×${q}=${p * q}`, `${a}×${b}=${a * b}`, `${p * q}−${a * b}=${det}`],
      };
    }
  }

  function render() {
    const title = phase === 'title';
    stage.dataset.phase = phase;
    stage.classList.toggle('glasses-on', glasses && !title);
    stage.style.setProperty('--sus', (title ? 0 : Math.min(1, mdl.streak / mdl.N)).toFixed(2));

    el.hudQ.textContent = title ? '–' : Math.min(mdl.verdicts.length + 1, mdl.total) + ' / ' + mdl.total;
    el.hudMode.textContent = MODES[cfg.mode];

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
    el.points.textContent = Math.max(0, Math.round(10 * (mdl.M - mdl.landed) / mdl.M));

    for (let i = 0; i < GRID; i++) {
      const cell = el.grid.children[i], rec = mdl.verdicts[i];
      let cls = 'cell';
      if (i >= mdl.total) cls += ' off';
      else if (rec) cls += ' ' + rec.v + (rec.inCatch ? ' catch' : '');
      else if (i === mdl.verdicts.length && phase === 'exam') cls += ' now';
      cell.className = cls;
      cell.textContent = rec ? (rec.v === 'load' ? '○' : '✕') : '';
    }

    el.glassesLabel.textContent = glasses && !title ? 'AI 안경 ON' : 'AI 안경 OFF';
    el.wear.textContent = glasses && !title ? 'AI 안경 착용 · 답 수신 중' : '맨눈';
    el.glassesBtn.classList.toggle('locked', cfg.mode !== 'manual');
    el.hint.innerHTML = cfg.mode === 'manual'
      ? '<b>Space</b> 를 누르면 AI 안경이 답을 불러 준다.<br>편하다. 그런데 뇌가 한가해진다.'
      : '<b>' + MODES[cfg.mode] + '</b> 대본을 재생하는 중.<br>안경은 대본대로 켜지고 꺼진다. <b>1</b> 을 누르면 수동 조작.';

    $$('.stepper').forEach((st) => {
      const key = st.dataset.key;
      $('output', st).textContent = key === 'winSec' ? cfg[key] + '초' : key === 'acc' ? cfg[key] + '%' : cfg[key];
    });
    $$('[data-mode]').forEach((b) => b.classList.toggle('on', b.dataset.mode === cfg.mode));
    el.ruleN.textContent = cfg.N;
    el.ruleM.textContent = cfg.M;
    el.btnMute.classList.toggle('off', muted);

    if (problem) {
      problem.cells.forEach((v, i) => { el.cells[i].textContent = v; });
      el.opt1.textContent = problem.options[0];
      el.opt2.textContent = problem.options[1];
      el.work.forEach((w, i) => { w.textContent = problem.work[i]; });
      el.whisper.textContent = '정답은 ' + (problem.key === 1 ? '①' : '②');
      el.qNo.textContent = Math.min(mdl.verdicts.length + 1, mdl.total);
    }
  }

  /* ================= 시험 진행 ================= */
  function beginWindow() {
    problem = makeProblem();
    if (script) glasses = script[mdl.verdicts.length] === '1';     // 시나리오는 창이 시작될 때 안경 상태를 정한다
    phase = 'exam';
    el.ringMark.classList.add('old');
    el.vtext.dataset.v = 'pending';
    el.vtext.textContent = '판독 중…';
    eeg.winT = eeg.t;
    render();
  }

  function playWindow() {
    winAnim = animate(el.ringBar, [{ strokeDashoffset: RING_C }, { strokeDashoffset: 0 }],
      { duration: cfg.winSec * 1000, easing: 'linear' });
    return winAnim.finished;
  }

  function readNoLoad() {       // 창이 끝나는 순간의 안경 상태가 그 창의 진짜 상태다
    let noload = glasses;
    if (cfg.acc < 100 && Math.random() * 100 >= cfg.acc) noload = !noload;     // 판별기가 틀리는 경우
    return noload;
  }

  function showVerdict(rec) {
    const n = mdl.verdicts.length, load = rec.v === 'load';
    eeg.marks.push({ t: eeg.t, v: rec.v });
    eeg.winT = null;
    el.ringMark.textContent = load ? '○' : '✕';
    el.ringMark.className = 'mark ' + rec.v;
    el.vtext.dataset.v = rec.v;
    el.vtext.textContent = load ? '부하 감지' : '부하 없음';
    if (load) {
      say(pick(SAY.calm));
      tell(`창 #${n} · ${pick(TELL.load)}`);
    } else if (rec.caught) {
      say('거기, 07번!');
      tell(`창 #${n} · 인지부하 없는 창이 ${mdl.N}번 이어졌다. 컨닝 적발 ${mdl.strikes}/${mdl.M}!`);
    } else {
      say(mdl.streak >= mdl.N - 1 ? pick(SAY.last) : mdl.streak / mdl.N < .5 ? pick(SAY.hmm) : pick(SAY.sus));
      tell(`창 #${n} · ${pick(TELL.noload)} (${mdl.streak}/${mdl.N})`);
    }
    render();
  }

  function playVerdict(rec) {
    animate(el.ringMark, [{ transform: 'scale(2.6) rotate(-24deg)', opacity: 0 }, { transform: 'none', opacity: 1 }],
      { duration: 170, easing: 'cubic-bezier(.3,1.5,.5,1)' });
    const cell = el.grid.children[mdl.verdicts.length - 1];
    if (cell) animate(cell, [{ transform: 'scale(2.2)' }, { transform: 'none' }], { duration: 200, easing: 'ease-out' });
    if (rec.v === 'noload') {
      const stroke = el.tally[mdl.streak - 1];       // 기록부에 한 획을 긋는다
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
    return wait(rec.caught ? 380 : 520);
  }

  // 컨닝 적발: 북 → 집중선 → 컷인 → 글씨 → 쿠나이. 모든 트랙을 처음에 한꺼번에 건다.
  function playCatch() {
    const k = mdl.strikes, T = 2250, FLY = 320, vis = 'visible';   // T: 컷인이 걷히는 시각(ms), FLY: 쿠나이 비행 시간
    const land = T + 60 + FLY;                              // 쿠나이가 꽂히는 시각
    phase = 'catch';
    stage.dataset.phase = phase;
    stage.dataset.fx = 'catch';
    el.slamSub.textContent = `『AI 안경의 술』 간파 · ${k}회째` + (mdl.M === 5 ? ' · 감점 2' : '');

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
    const noload = mdl.verdicts.filter((r) => r.v === 'noload').length;
    phase = 'end';
    endedAt = performance.now();
    stage.dataset.end = kind;
    el.endStamp.textContent = fail ? '失格' : '合格';
    el.endL1.textContent = fail ? '수험번호 07번, 실격!' : '…제1시험, 통과다.';
    el.endL2.textContent = fail ? `컨닝 ${mdl.strikes}회 적발. 같은 조 2명도 함께 실격이다.`
      : mdl.strikes ? `적발 ${mdl.strikes}회. 아슬아슬했다, 07번.` : '적발 0회. 끝까지 제 머리로 풀었다.';
    el.endStats.textContent = `판독한 창 ${mdl.verdicts.length}개 · 인지부하 없음 ${noload}개 · 적발 ${mdl.strikes}회`;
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

    if (fail) {         // 같은 조도 함께 실격
      [el.mate1, el.mate2].forEach((mate, i) => {
        const at = 3200 + i * 320;
        animate(mate, [{ opacity: 0, transform: 'translateY(18px)' }, { opacity: 1, transform: 'none' }], { duration: 220, delay: at - 250, ...back });
        animate($('i', mate), [{ transform: 'rotate(-30deg) scale(3)', opacity: 0 }, { transform: 'rotate(-14deg) scale(1)', opacity: 1 }],
          { duration: 160, delay: at, easing: 'cubic-bezier(.3,1.4,.5,1)', ...back });
        cue(at, () => sfx.thunk());
      });
    }
    const tail = fail ? 4000 : 3100;
    animate(el.endStats, [{ opacity: 0 }, { opacity: .8 }], { duration: 400, delay: tail, ...back });
    animate(el.endAgain, [{ opacity: 0 }, { opacity: 1 }], { duration: 400, delay: tail + 300, ...back });
    return wait(tail + 700);
  }

  async function exam(my) {
    try {
      while (my === run) {
        beginWindow();
        await playWindow();
        const rec = Engine.step(mdl, readNoLoad());
        showVerdict(rec);
        await playVerdict(rec);
        if (rec.caught) {
          await playCatch();
          if (Engine.failed(mdl)) { await playEnd('fail'); return; }
        }
        if (Engine.done(mdl)) { await playEnd('pass'); return; }
      }
    } catch (err) {
      if (!err || err.name !== 'AbortError') throw err;       // "처음으로"나 재시작으로 취소된 흐름은 조용히 끝낸다
    }
  }

  function startExam() {
    stopAll();
    delete stage.dataset.end;
    script = cfg.mode === 'manual' ? null : Engine.script(cfg.mode, cfg.N, cfg.M);
    mdl = Engine.initial(cfg.N, cfg.M, script ? script.length : MANUAL_TOTAL);
    glasses = false;
    startedAt = performance.now();
    endedAt = 0;
    eeg.marks.length = 0;
    el.ringMark.textContent = '';
    say('시작.');
    tell('시험 시작. 뇌파 판독기가 창마다 지켜본다.');
    sfx.start();
    exam(run);
  }

  function toTitle() {
    stopAll();
    delete stage.dataset.end;
    script = null;
    mdl = Engine.initial(cfg.N, cfg.M, MANUAL_TOTAL);
    phase = 'title';
    glasses = false;
    problem = null;
    startedAt = 0;
    eeg.winT = null;
    eeg.marks.length = 0;
    el.ringMark.textContent = '';
    el.vtext.dataset.v = 'idle';
    el.vtext.textContent = '대기';
    say('…');
    tell('시험관이 교실에 들어섰다.');
    render();
  }

  /* ================= 가짜 뇌파 =================
     앱의 데모 기록과 같은 생각: 푸는 중에는 전두 세타가, 한가할 때는 후방 알파가 커진다. */
  const CH = ['Fz', 'C3', 'Cz', 'C4', 'Pz', 'PO7', 'Oz', 'PO8'];
  const TH_W = [1, .6, .8, .6, .5, .3, .3, .3];
  const AL_W = [.3, .4, .4, .4, .8, 1, 1, 1];
  const FS = 100, SPAN = 6, NS = FS * SPAN;
  const eeg = {
    buf: CH.map(() => new Float32Array(NS)), head: 0, t: 0, gTh: .6, gAl: .6,
    ph: CH.map(() => [Math.random() * 6.283, Math.random() * 6.283, Math.random() * 6.283]),
    lp: new Float32Array(CH.length), marks: [], winT: null, ctx: null, w: 0, h: 0,
  };

  function simulate(sec) {
    if (sec - eeg.t > SPAN) eeg.t = sec - SPAN;       // 처음 열었거나 탭이 쉬었다 돌아온 경우
    const solving = phase === 'exam' || phase === 'catch';
    const toTh = solving ? (glasses ? .25 : 1) : .55, toAl = solving ? (glasses ? 1 : .3) : .55;
    while (eeg.t < sec) {
      eeg.gTh += (toTh - eeg.gTh) * .03;
      eeg.gAl += (toAl - eeg.gAl) * .03;
      for (let c = 0; c < CH.length; c++) {
        const p = eeg.ph[c], w = 6.283 * eeg.t;
        const theta = Math.sin(w * (5.6 + c * .07) + p[0]) + .5 * Math.sin(w * (6.9 - c * .05) + p[1]);
        const alpha = Math.sin(w * (9.8 + c * .09) + p[2]) + .4 * Math.sin(w * (11.1 - c * .06) + p[0] * 1.7);
        eeg.lp[c] += (Math.random() * 2 - 1 - eeg.lp[c]) * .25;
        eeg.buf[c][eeg.head] = TH_W[c] * eeg.gTh * theta * .55 + AL_W[c] * eeg.gAl * alpha * .6 + eeg.lp[c] * .5;
      }
      eeg.head = (eeg.head + 1) % NS;
      eeg.t += 1 / FS;
    }
  }

  function drawEEG() {
    const c = eeg.ctx, w = eeg.w, h = eeg.h;
    if (!c) return;
    const L = 96, R = w - 12, pw = R - L, rowH = h / CH.length;
    const xOf = (t) => R - (eeg.t - t) / SPAN * pw;
    c.clearRect(0, 0, w, h);

    if (eeg.winT !== null && phase === 'exam') {       // 지금 판독 중인 창
      const x0 = Math.max(L, xOf(eeg.winT));
      c.fillStyle = 'rgba(99, 223, 199, .1)';
      c.fillRect(x0, 0, R - x0, h);
    }

    eeg.marks = eeg.marks.filter((m) => eeg.t - m.t < SPAN);       // 지난 창의 경계와 판정
    c.font = '700 30px "Yuji Boku", serif';
    c.textAlign = 'right';
    c.textBaseline = 'top';
    c.lineWidth = 2;
    for (const m of eeg.marks) {
      const x = xOf(m.t), color = m.v === 'load' ? 'rgba(99, 223, 199, .75)' : 'rgba(255, 122, 92, .95)';
      c.strokeStyle = color;
      c.setLineDash([8, 8]);
      c.beginPath();
      c.moveTo(x, 0);
      c.lineTo(x, h);
      c.stroke();
      c.fillStyle = color;
      c.fillText(m.v === 'load' ? '○' : '✕', x - 8, 6);
    }
    c.setLineDash([]);

    c.lineWidth = 2.4;
    c.lineJoin = 'round';
    c.font = '600 24px "Noto Sans KR", sans-serif';
    c.textAlign = 'left';
    c.textBaseline = 'middle';
    for (let i = 0; i < CH.length; i++) {
      const y0 = rowH * (i + .5), buf = eeg.buf[i];
      c.fillStyle = '#9dafbf';
      c.fillText(CH[i], 16, y0);
      c.strokeStyle = '#63dfc7';
      c.beginPath();
      for (let k = 0; k < NS; k++) {
        const x = L + k / (NS - 1) * pw, y = y0 - buf[(eeg.head + k) % NS] * rowH * .3;
        if (k) c.lineTo(x, y); else c.moveTo(x, y);
      }
      c.stroke();
    }
    el.barTheta.style.width = Math.round(eeg.gTh * 100) + '%';
    el.barAlpha.style.width = Math.round(eeg.gAl * 100) + '%';
  }

  function frame(now) {
    requestAnimationFrame(frame);
    simulate(now / 1000);
    drawEEG();

    // 시험지의 풀이는 창이 진행되는 만큼 한 줄씩 나타난다
    let p = 0;
    if (winAnim && winAnim.effect) {
      const timing = winAnim.effect.getComputedTiming().progress;
      p = timing === null ? (winAnim.playState === 'finished' ? 1 : 0) : timing;
    }
    el.work.forEach((line, i) => line.classList.toggle('on', phase === 'exam' ? p > .18 + i * .26 : phase !== 'title'));

    const t = startedAt ? Math.max(0, ((endedAt || now) - startedAt) / 1000) : 0;
    const text = String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(Math.floor(t % 60)).padStart(2, '0');
    if (el.hudTime.textContent !== text) el.hudTime.textContent = text;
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
  function setMode(mode) {
    if (!MODES[mode]) return;
    cfg.mode = mode;
    if (phase === 'title') render(); else startExam();
  }
  function bump(key, dir) {
    const list = STEPS[key];
    const i = Math.max(0, list.indexOf(cfg[key]));
    const next = list[Math.min(list.length - 1, Math.max(0, i + dir))];
    if (next === cfg[key]) return;
    cfg[key] = next;
    if (key !== 'N' && key !== 'M') { render(); return; }         // 창 길이와 정확도는 다음 창부터 적용
    if (phase === 'title') { mdl = Engine.initial(cfg.N, cfg.M, MANUAL_TOTAL); render(); } else startExam();
  }
  function toggleGlasses() {
    if (phase !== 'exam' && phase !== 'catch') return;
    if (cfg.mode !== 'manual') { tell('대본을 재생하는 중에는 안경을 직접 켜고 끌 수 없다. 1을 누르면 수동 조작으로 바뀐다.'); return; }
    glasses = !glasses;
    sfx.click();
    render();
  }
  function toggleMute() { muted = !muted; sfx.mute(muted); render(); }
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
      case 'Space': e.preventDefault(); toggleGlasses(); break;
      case 'Enter': case 'NumpadEnter': e.preventDefault(); if (phase === 'title' || phase === 'end') startExam(); break;
      case 'KeyR': toTitle(); break;
      case 'KeyM': toggleMute(); break;
      case 'KeyF': toggleFull(); break;
      case 'Digit1': case 'Digit2': case 'Digit3': case 'Digit4': setMode(MODE_KEYS[+e.code.slice(5) - 1]); break;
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
    else if (btn.id === 'glassesBtn') toggleGlasses();
    else if (btn.dataset.mode) setMode(btn.dataset.mode);
    else if (btn.dataset.d) bump(btn.parentNode.dataset.key, +btn.dataset.d);
  });
  el.end.addEventListener('click', () => { if (phase === 'end') { sfx.unlock(); startExam(); } });
  window.addEventListener('resize', fit);
  ['dragover', 'drop'].forEach((type) => window.addEventListener(type, (e) => e.preventDefault()));      // 파일을 떨어뜨려도 페이지가 바뀌지 않게

  /* ================= 확인용 정지 화면 ================= */
  function debugScene() {
    const seek = num('t', null);
    if (SCENE === 'title') return;
    stopAll();
    if (!qs.has('src')) cfg.mode = SCENE === 'passed' ? 'sneaky' : 'blatant';
    script = Engine.script(cfg.mode, cfg.N, cfg.M) || Engine.script('blatant', cfg.N, cfg.M);
    mdl = Engine.initial(cfg.N, cfg.M, script.length);
    startedAt = performance.now() - 47000;
    const feed = (bits, settleLast) => {
      let last = null;
      for (let i = 0; i < bits.length; i++) {
        last = Engine.step(mdl, bits[i] === '1');
        if (last.caught && (settleLast || i < bits.length - 1)) Engine.settle(mdl);
      }
      return last;
    };
    if (SCENE === 'exam') {             // 한 번 적발된 뒤 다시 의심이 쌓이는 중
      feed(script.slice(0, 2 + cfg.N * 2 - 1), true);
      beginWindow();
      playWindow();
      seekAll(seek === null ? cfg.winSec * 620 : seek);
    } else if (SCENE === 'caught') {    // 두 번째 적발의 순간
      const rec = feed(script.slice(0, 2 + cfg.N * 2), false);
      problem = makeProblem();
      glasses = true;
      phase = 'exam';
      showVerdict(rec);
      playCatch();
      seekAll(seek === null ? 1500 : seek);
    } else if (SCENE === 'failed' || SCENE === 'passed') {
      feed(script, true);
      problem = makeProblem();
      glasses = SCENE === 'failed';
      playEnd(SCENE === 'failed' ? 'fail' : 'pass');
      seekAll(seek === null ? 60000 : seek);
    }
  }

  /* ================= 시작 ================= */
  for (let i = 0; i < GRID; i++) el.grid.appendChild(document.createElement('span'));
  fit();
  eeg.w = el.canvas.width = Math.max(2, el.canvas.clientWidth * 2);
  eeg.h = el.canvas.height = Math.max(2, el.canvas.clientHeight * 2);
  eeg.ctx = el.canvas.getContext('2d');
  eeg.t = performance.now() / 1000 - SPAN;      // 열자마자 스트립이 꽉 차 보이도록 지난 6초를 미리 만든다
  toTitle();
  loadArt();
  if (DEBUG) debugScene();
  else if (qs.has('auto')) startExam();       // ?src=blatant&auto 처럼 열면 시작 화면 없이 바로 재생한다
  requestAnimationFrame(frame);
})();
