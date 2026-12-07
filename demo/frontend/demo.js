(() => {
  const API = (window.API_URL || 'http://localhost:8000').replace(/\/$/, '');
  const NAMES = {normal: 'Normal', penyok: 'Penyok', label_miring: 'Label miring', label_hilang: 'Label hilang'};
  const COLOR = k => getComputedStyle(document.documentElement).getPropertyValue('--c-' + k).trim();
  const $ = id => document.getElementById(id);
  const cv = $('view'), ctx = cv.getContext('2d'), drop = $('drop'), input = $('file'), status = $('status');

  const setStatus = (t, err) => { status.textContent = t || ''; status.className = 'app__status' + (err ? ' err' : ''); };
  const pick = () => input.click();
  $('pick').onclick = pick; $('again').onclick = pick; drop.onclick = pick;
  drop.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } };
  ['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => { if (e.dataTransfer.files[0]) run(e.dataTransfer.files[0]); });
  input.onchange = () => { if (input.files[0]) run(input.files[0]); input.value = ''; };
  document.querySelectorAll('[data-sample]').forEach(b => b.addEventListener('click', async e => {
    e.stopPropagation();
    const blob = await (await fetch(b.dataset.sample)).blob();
    run(new File([blob], b.dataset.sample.split('/').pop(), {type: blob.type}));
  }));

  async function run(file) {
    if (file.size > 15 * 1024 * 1024) return setStatus('Foto terlalu besar, maksimal 15 MB.', true);
    ['pick', 'again'].forEach(i => $(i).disabled = true);
    setStatus('Memproses. Jika server baru bangun, bisa sampai 1 menit.');
    try {
      const fd = new FormData(); fd.append('file', file);
      const res = await fetch(API + '/predict', {method: 'POST', body: fd});
      if (!res.ok) {
        let msg = 'Server menolak foto (' + res.status + ').';
        try { msg = (await res.json()).detail || msg; } catch (e) { /* keep default */ }
        throw new Error(msg);
      }
      await show(await res.json());
      setStatus('');
    } catch (e) {
      setStatus(e.message === 'Failed to fetch' ? 'Server tidak terjangkau. Coba lagi sebentar lagi.' : e.message, true);
    } finally { ['pick', 'again'].forEach(i => $(i).disabled = false); }
  }

  function majority(models) {
    const c = {};
    Object.values(models).forEach(m => { c[m.label] = (c[m.label] || 0) + 1; });
    const top = Object.entries(c).sort((a, b) => b[1] - a[1]);
    return {label: top[0][0], votes: top[0][1], total: Object.keys(models).length, tie: !!top[1] && top[1][1] === top[0][1]};
  }

  function drawBox(img, det) {
    cv.width = img.naturalWidth; cv.height = img.naturalHeight; cv.hidden = false; $('preview').hidden = true;
    ctx.drawImage(img, 0, 0);
    if (!det.bbox) return;
    const b = det.bbox, x = b.x0 * cv.width, y = b.y0 * cv.height, w = (b.x1 - b.x0) * cv.width, h = (b.y1 - b.y0) * cv.height;
    const lw = Math.max(3, cv.width / 220);
    ctx.lineWidth = lw; ctx.strokeStyle = '#3ddc97'; ctx.fillStyle = 'rgba(61,220,151,.10)';
    ctx.setLineDash(det.approximate ? [lw * 3, lw * 2] : []);
    ctx.fillRect(x, y, w, h); ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
    const fs = Math.max(14, cv.width / 38), text = det.approximate ? 'botol (perkiraan)' : 'botol';
    ctx.font = '600 ' + fs + 'px Outfit, system-ui, sans-serif';
    const tw = ctx.measureText(text).width + fs * .8, ty = y - fs * 1.5 > 0 ? y - fs * 1.5 : y;
    ctx.fillStyle = '#3ddc97'; ctx.fillRect(x, ty, tw, fs * 1.5);
    ctx.fillStyle = '#06251a'; ctx.fillText(text, x + fs * .4, ty + fs * 1.1);
  }

  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));

  function show(d) {
    return new Promise(resolve => {
      const img = new Image();
      img.onload = () => {
        drawBox(img, d.detection);
        $('again').hidden = false;
        const maj = majority(d.models);
        let html = '';
        if (!d.detection.found) html += '<p class="res__warn">ROI botol belum dapat dipastikan. Tiap model tetap memakai preprocessing masing-masing, sehingga hasil perlu diperiksa.</p>';
        else if (d.detection.approximate) html += '<p class="res__warn">Kotak botol hanya perkiraan dari posisi tutup, bukan hasil pengukuran kontur.</p>';
        html += '<p class="res__verdict"><span class="res__big" style="color:' + COLOR(maj.label) + '">' + NAMES[maj.label] + '</span>' +
                '<span class="res__note">' + maj.votes + ' dari ' + maj.total + ' model sepakat' + (maj.tie ? ' (seri)' : '') + '</span></p>';
        for (const m of Object.values(d.models)) {
          html += '<div class="m"><div class="m__head"><span class="m__name">' + esc(m.title) + '</span><span class="m__pill" style="background:' + COLOR(m.label) + '">' + NAMES[m.label] + '</span></div>';
          if (m.probabilities) {
            html += '<div class="m__bars">';
            Object.entries(m.probabilities).sort((a, b) => b[1] - a[1]).forEach(([c, p], i) => {
              html += '<div class="m__bar' + (i === 0 ? ' top' : '') + '"><span>' + NAMES[c] + '</span><i><b style="width:' + (p * 100).toFixed(1) +
                      '%;background:' + COLOR(c) + '"></b></i><span>' + (p * 100).toFixed(0) + '%</span></div>';
            });
            html += '</div>';
          } else html += '<p class="m__plain">Model klasik, tanpa skor probabilitas.</p>';
          html += '</div>';
        }
        html += '<p class="res__note">Persentase adalah keluaran classifier dan belum dikalibrasi. Suara terbanyak hanya pembanding antarmodel.</p>';
        $('empty').hidden = true; $('out').hidden = false; $('out').innerHTML = html;
        resolve();
      };
      img.src = d.preview;
    });
  }
})();
