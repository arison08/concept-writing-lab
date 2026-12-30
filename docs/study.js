'use strict';
// The chart uses unrounded differences and equal fold or class weights.
const one = css => document.querySelector(css);
function addChoices(control, names) {
  names.forEach(name => control.add(new Option(name, name)));
  control.hidden = false;
}
function plot(css, rows, first, decimals, suffix) {
  const bars = document.querySelectorAll(css+' > div');
  return Array.from(bars, (bar, i) => {
    const value = rows.reduce((sum, row) => sum + row[first+i], 0) / rows.length;
    bar.querySelector('strong').textContent = value.toFixed(decimals) + suffix;
    bar.querySelector('i').style.width = value + '%';
    return value;
  });
}
const target = one('#target');
const buttons = document.querySelectorAll('[data-net]');
addChoices(target, [...new Set(rankingRows.map(r => r[1]))].sort());
function rank() {
  const net = one('[data-net][aria-pressed="true"]').dataset.net;
  const rows = rankingRows.filter(r => r[0] === net && (!target.value || r[1] === target.value));
  const scores = plot('#bars', rows, 3, 2, '%');
  const diff = scores[3] - scores[0];
  one('#foldCount').textContent = rows.length + ' folds';
  one('#delta').textContent = 'Changing both steps '+(diff < 0 ? 'reduced' : 'increased')+
    ' the win rate by '+Math.abs(diff).toFixed(2)+' percentage points.';
}
buttons.forEach(b => b.addEventListener('click', () => {
  buttons.forEach(other => other.setAttribute('aria-pressed', String(other === b)));
  rank();
}));
one('#tools').hidden = false;
target.addEventListener('change', rank);
rank();
const object = one('#object');
addChoices(object, apRows.map(r => r[0]));
function detection() {
  plot('#apbars', apRows.filter(r => !object.value || r[0] === object.value), 1, 1, '');
}
object.addEventListener('change', detection);
detection();
document.querySelectorAll('.tokens').forEach(strip => {
  for (let i=1; i<=16; i++) {
    const step = document.createElement('span');
    step.textContent = i;
    strip.append(step);
  }
});

// Direct links to a chapter should reveal its content for keyboard and mobile readers.
function revealChapter() {
  const chapter = document.getElementById(location.hash.slice(1));
  if (chapter && chapter.tagName === 'DETAILS') chapter.open = true;
}
window.addEventListener('hashchange', revealChapter);
revealChapter();
