const stages = [
  ["Input", "784", "Flatten", "28 × 28 piksellik görüntü satır satır okunur. Her pikselin parlaklığı 0 ile 1 arasında bir değere dönüşür.", "28 × 28 → 784", 0],
  ["Hidden Layer 1", "256", "Dense · ReLU · Dropout", "256 nöronun her biri tüm piksellerden bilgi alır. ReLU negatif değerleri sıfırlar. Eğitimde Dropout, nöronların %30’unu rastgele devre dışı bırakır.", "784 → 256", 200960],
  ["Hidden Layer 2", "128", "Dense · ReLU · Dropout", "İkinci katman, ilk katmanın çıkardığı özellikleri 128 nöronda bir araya getirir. Bu katmanda da eğitim sırasında %30 Dropout uygulanır.", "256 → 128", 32896],
  ["Output", "10", "Dense · Softmax", "Softmax, 10 skoru toplamı 1 olan olasılıklara dönüştürür. En yüksek olasılığa sahip rakam modelin tahminidir.", "128 → 10", 1290]
];

// A subset of neurons is drawn. Labels give the full layer sizes.
function diagram(i) {
  const count = [9, 7, 5, 3];
  const positions = n => Array.from({length:n}, (_, j) => 80 + (j - (n - 1) / 2) * 17);
  let lines = "", nodes = "";
  for (const y of positions(count[i])) {
    if (i < count.length - 1) {
      for (const end of positions(count[i+1])) {
        lines += `<path d="M100 ${y}L300 ${end}"/>`;
      }
    }
    nodes += `<circle cx="100" cy="${y}" r="5.5"/>`;
  }
  return `<svg viewBox="0 0 200 160" aria-hidden="true"><g stroke="#d1caef" stroke-width=".85">${lines}</g><g stroke="currentColor" stroke-width="2" fill="white">${nodes}</g></svg>`;
}

export function renderArchitecture(network, detail) {
  stages.forEach(([name, size, layers, info, shape, params], i) => {
    const button = document.createElement("button");
    button.innerHTML = `${diagram(i)}<strong lang="en">${name}</strong><span>${size}</span>`;
    const panel = document.createElement("section");
    panel.innerHTML = `
        <div><h3>${layers}</h3><p>${info}</p></div>
        <dl><dt>Boyut değişimi</dt><dd>${shape}</dd></dl>
        <dl><dt>Parametre</dt><dd>${params.toLocaleString("tr-TR")}</dd></dl>`;
    detail.append(panel);
    button.onclick = () => {
      for (const b of network.children) b.setAttribute("aria-pressed", b === button);
      for (const item of detail.children) item.setAttribute("aria-hidden", item !== panel);
    };
    network.append(button);
  });
  network.children[1].click();
}
