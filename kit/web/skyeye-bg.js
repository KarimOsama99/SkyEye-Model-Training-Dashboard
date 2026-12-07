/* ==========================================================================
   SKY // EYE PARTICLE & RADAR SCAN CANVAS - PURE BLACK EDITION
   Neutral grayscale particles with Red & Cyan accents (Zero navy blue)
   ========================================================================== */

(function(){
  var canvas = document.getElementById('scan-canvas');
  if (!canvas) {
    canvas = document.createElement('canvas');
    canvas.id = 'scan-canvas';
    document.body.prepend(canvas);
  }
  var ctx = canvas.getContext('2d');
  var W, H, nodes = [], scanX = 0, RAF;
  var COLS = {
    neutral: { r: 42, g: 44, b: 48 },   /* Neutral dark metallic gray */
    active:  { r: 255, g: 26, b: 78 },   /* Neon Red */
    warn:    { r: 245, g: 196, b: 0 },   /* Amber */
    cyan:    { r: 0, g: 232, b: 255 }    /* Cyber Cyan */
  };

  function resize() {
    W = canvas.width = window.innerWidth;
    H = canvas.height = window.innerHeight;
  }

  function rf(a, b) {
    return a + Math.random() * (b - a);
  }

  function mkNode() {
    return {
      x: rf(0, W),
      y: rf(0, H),
      vx: rf(-0.16, 0.16),
      vy: rf(-0.16, 0.16),
      r: rf(1.2, 2.4),
      state: 'neutral',
      timer: Math.floor(rf(80, 280)),
      phase: rf(0, Math.PI * 2),
      conns: []
    };
  }

  function init() {
    var n = Math.min(65, Math.floor((W * H) / 20000));
    nodes = [];
    for (var i = 0; i < n; i++) nodes.push(mkNode());
  }

  function buildConns() {
    var mx = W < 700 ? 90 : 130;
    nodes.forEach(function(n) { n.conns = []; });
    for (var i = 0; i < nodes.length; i++) {
      for (var j = i + 1; j < nodes.length; j++) {
        var dx = nodes[i].x - nodes[j].x,
            dy = nodes[i].y - nodes[j].y,
            d = Math.sqrt(dx * dx + dy * dy);
        if (d < mx) {
          nodes[i].conns.push({ n: nodes[j], d: d, mx: mx });
          nodes[j].conns.push({ n: nodes[i], d: d, mx: mx });
        }
      }
    }
  }

  var tick = 0, sDir = 1;
  function update() {
    tick++;
    scanX += 0.5 * sDir;
    if (scanX > W + 70) sDir = -1;
    if (scanX < -70) sDir = 1;

    nodes.forEach(function(n) {
      n.x += n.vx;
      n.y += n.vy;
      if (n.x < -20) n.x = W + 20;
      if (n.x > W + 20) n.x = -20;
      if (n.y < -20) n.y = H + 20;
      if (n.y > H + 20) n.y = -20;
      n.phase += 0.035;
      n.timer--;

      if (n.timer <= 0) {
        var r = Math.random();
        if (n.state === 'neutral') {
          if (r < 0.12) n.state = 'active';
          else if (r < 0.05) n.state = 'cyan';
          n.timer = Math.floor(rf(80, 240));
        } else if (n.state === 'active') {
          if (r < 0.14) n.state = 'cyan';
          else if (r < 0.4) n.state = 'neutral';
          n.timer = Math.floor(rf(60, 160));
        } else if (n.state === 'cyan') {
          if (r < 0.25) n.state = 'active';
          else if (r < 0.5) n.state = 'neutral';
          n.timer = Math.floor(rf(80, 200));
        } else {
          n.state = 'neutral';
          n.timer = Math.floor(rf(60, 150));
        }
      }
    });

    if (tick % 90 === 0) buildConns();
  }

  function gc(n) {
    var c = COLS[n.state] || COLS.neutral;
    var p = 0.6 + 0.4 * Math.sin(n.phase);
    var a = (n.state === 'neutral') ? 0.18 * p : 0.65 * p;
    return { c: c, a: a };
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);

    /* Subtle Radar scan glow vertical curtain */
    var g = ctx.createLinearGradient(scanX - 50, 0, scanX + 50, 0);
    g.addColorStop(0, 'rgba(255, 26, 78, 0)');
    g.addColorStop(0.5, 'rgba(255, 26, 78, 0.03)');
    g.addColorStop(1, 'rgba(255, 26, 78, 0)');
    ctx.fillStyle = g;
    ctx.fillRect(scanX - 50, 0, 100, H);

    /* Vertical scan laser */
    ctx.beginPath();
    ctx.moveTo(scanX, 0);
    ctx.lineTo(scanX, H);
    var lg = ctx.createLinearGradient(0, 0, 0, H);
    lg.addColorStop(0, 'rgba(255, 26, 78, 0)');
    lg.addColorStop(0.3, 'rgba(255, 26, 78, 0.28)');
    lg.addColorStop(0.7, 'rgba(255, 26, 78, 0.28)');
    lg.addColorStop(1, 'rgba(255, 26, 78, 0)');
    ctx.strokeStyle = lg;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    /* Connection edges */
    nodes.forEach(function(n) {
      n.conns.forEach(function(conn) {
        if (conn.n.x < n.x) return;
        var nc = gc(n), nc2 = gc(conn.n);
        var a = Math.min(nc.a, nc2.a) * (1 - conn.d / conn.mx) * 0.42;
        if (a < 0.015) return;
        var c = (n.state !== 'neutral') ? nc.c : nc2.c;
        ctx.beginPath();
        ctx.moveTo(n.x, n.y);
        ctx.lineTo(conn.n.x, conn.n.y);
        ctx.strokeStyle = 'rgba(' + c.r + ',' + c.g + ',' + c.b + ',' + a + ')';
        ctx.lineWidth = 0.7;
        ctx.stroke();
      });
    });

    /* RF Nodes */
    nodes.forEach(function(n) {
      var nc = gc(n);
      var c = nc.c;
      var r = n.r * (1 + 0.16 * Math.sin(n.phase));
      if (n.state !== 'neutral') {
        var gr = ctx.createRadialGradient(n.x, n.y, 0, n.x, n.y, r * 5);
        gr.addColorStop(0, 'rgba(' + c.r + ',' + c.g + ',' + c.b + ',' + (nc.a * 0.45) + ')');
        gr.addColorStop(1, 'rgba(' + c.r + ',' + c.g + ',' + c.b + ',0)');
        ctx.beginPath();
        ctx.arc(n.x, n.y, r * 5, 0, Math.PI * 2);
        ctx.fillStyle = gr;
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(' + c.r + ',' + c.g + ',' + c.b + ',' + nc.a + ')';
      ctx.fill();
    });
  }

  function loop() {
    update();
    draw();
    RAF = requestAnimationFrame(loop);
  }

  document.addEventListener('visibilitychange', function() {
    if (document.hidden) cancelAnimationFrame(RAF);
    else loop();
  });

  window.addEventListener('resize', function() {
    resize();
    init();
    buildConns();
  });

  resize();
  init();
  buildConns();
  loop();
})();
