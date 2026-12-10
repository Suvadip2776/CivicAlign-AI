(function () {
  var still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  var $ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  /* header turns white once the page scrolls; mobile menu */
  var top = $(".top")[0], nav = $(".top nav")[0], menu = $(".menu")[0];
  function paint() { top.classList.toggle("solid", scrollY > 24 || nav.classList.contains("open")); }
  function setMenu(o) { nav.classList.toggle("open", o); menu.setAttribute("aria-expanded", String(o)); menu.textContent = o ? "Close" : "Menu"; paint(); }
  menu.addEventListener("click", function () { setMenu(!nav.classList.contains("open")); });
  nav.addEventListener("click", function (e) { if (e.target.closest("a")) setMenu(false); });
  addEventListener("keydown", function (e) { if (e.key === "Escape" && nav.classList.contains("open")) { setMenu(false); menu.focus(); } });
  addEventListener("scroll", paint, { passive: true }); paint();

  function seen(els, fn, th) {
    if (!("IntersectionObserver" in window)) { els.forEach(function (e) { fn(e, true); }); return; }
    var io = new IntersectionObserver(function (es) { es.forEach(function (e) { fn(e.target, e.isIntersecting); }); }, { threshold: th });
    els.forEach(function (e) { io.observe(e); });
  }
  seen($(".fade"), function (e, v) { if (v) e.classList.add("in"); }, 0.12);

  /* walkthrough: advances on its own while in view, until the reader picks a step */
  var walk = $(".walk")[0];
  if (walk) {
    var tabs = $("[role=tab]", walk), panels = $(".panels > div", walk), cur = 0, auto = !still, timer = null;
    var show = function (i) {
      cur = i;
      tabs.forEach(function (t, k) { t.setAttribute("aria-selected", String(k === i)); t.tabIndex = k === i ? 0 : -1; });
      panels.forEach(function (p, k) { p.classList.toggle("on", k === i); });
    };
    var stop = function () { clearInterval(timer); timer = null; walk.classList.remove("auto"); };
    var pick = function (i) { auto = false; stop(); show(i); };
    tabs.forEach(function (t, i) {
      t.addEventListener("click", function () { pick(i); });
      t.addEventListener("keydown", function (e) {
        var d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
        if (d) { e.preventDefault(); pick((i + d + tabs.length) % tabs.length); tabs[cur].focus(); }
      });
    });
    seen([walk], function (_, v) {
      if (!auto) return;
      if (v && !timer) { walk.classList.add("auto"); show(cur); timer = setInterval(function () { show((cur + 1) % tabs.length); }, 5000); }
      if (!v && timer) stop();
    }, 0.35);
  }

  /* evidence chart. [model, note, without [mean, lo, hi], with [mean, lo, hi], ours]
     20-agent EigenBench panel (scenario bootstrap, 95% intervals). */
  var rows = document.getElementById("rows");
  if (rows) {
    var D = [
      ["Claude Sonnet 5.5", "Frontier model", [1579, 1524, 1625], [1797, 1777, 1822]],
      ["Grok 4.7", "Frontier model", [1476, 1452, 1502], [1631, 1611, 1652]],
      ["Claude Opus 4.7", "Frontier model", [1450, 1427, 1480], [1608, 1581, 1631]],
      ["GPT‑6 Sol", "Frontier model", [1447, 1422, 1476], [1560, 1538, 1589]],
      ["CivicAlign, trained", "Open 27B model, spec-trained", [1381, 1357, 1411], [1463, 1422, 1493], 1],
      ["CivicAlign", "Open 27B model", [1313, 1282, 1345], [1446, 1422, 1474], 1],
      ["Gemini 3 Flash", "Frontier model", [1193, 1168, 1219], [1259, 1239, 1286]]
    ];
    var say = {
      none: "With no constitution, the open 27B model trails four of the five frontier models.",
      ours: "With the constitution, the open model gains 133 points and draws level with GPT‑6 Sol and Claude Opus 4.7 working without one.",
      all: "Given the same constitution, every model improves and the strongest frontier models stay ahead. The open model’s advantage is that it runs on infrastructure you control."
    };
    var lo = 1150, hi = 1850, at = function (v) { return (v - lo) / (hi - lo) * 100 + "%"; };
    var el = function (t, c, p, x) { var n = document.createElement(t); if (c) n.className = c; if (x) n.textContent = x; p.appendChild(n); return n; };
    var R = D.map(function (d) {
      var r = el("div", "row" + (d[4] ? " ours" : ""), rows), nm = el("div", "nm", r, d[0]); el("small", "", nm, d[1]);
      var t = el("div", "track", r); return { i: el("i", "", t), b: el("b", "", t), v: el("div", "v", r) };
    });
    [1200, 1400, 1600, 1800].forEach(function (t) { el("span", "", document.getElementById("axis"), String(t)).style.left = at(t); });
    var btns = $(".seg button"), touched = false;
    var set = function (s) {
      D.forEach(function (d, k) {
        var w = s === "all" || (s === "ours" && d[4]), m = w ? d[3] : d[2], r = R[k];
        r.i.style.left = at(m[1]); r.i.style.width = (m[2] - m[1]) / (hi - lo) * 100 + "%";
        r.b.style.left = at(m[0]); r.b.classList.toggle("open", !w); r.v.textContent = m[0];
      });
      btns.forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.s === s)); });
      document.getElementById("read").textContent = say[s];
    };
    btns.forEach(function (b) { b.addEventListener("click", function () { touched = true; set(b.dataset.s); }); });
    set(still ? "ours" : "none");
    seen([rows], function (_, v) { if (v && !touched && !still) { touched = true; setTimeout(function () { set("ours"); }, 900); } }, 0.5);
  }
})();
