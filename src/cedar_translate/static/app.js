const tabs = document.querySelectorAll('.tab');
const panels = {
  en2leb: document.getElementById('tab-en2leb'),
  leb2en: document.getElementById('tab-leb2en')
};

tabs.forEach(btn => {
  btn.addEventListener('click', () => {
    tabs.forEach(x => x.classList.remove('active'));
    Object.values(panels).forEach(x => x.classList.remove('active'));
    btn.classList.add('active');
    panels[btn.dataset.tab].classList.add('active');
  });
});

function setVisible(id, visible) {
  document.getElementById(id).classList.toggle('hidden', !visible);
}

async function postJSON(url, payload) {
  const res = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  if (!res.ok) {
    let detail = 'Request failed.';
    try {
      const data = await res.json();
      detail = data.detail || JSON.stringify(data);
    } catch (_) {}
    throw new Error(detail);
  }
  return await res.json();
}

document.getElementById('translate-en-btn').addEventListener('click', async () => {
  setVisible('en-error', false);
  setVisible('en-loading', true);
  document.getElementById('arabic-output').value = '';
  document.getElementById('translit-output').value = '';
  try {
    const payload = {
      text: document.getElementById('en-input').value,
      speaker_gender: document.getElementById('speaker-gender').value,
      subject_gender: document.getElementById('subject-gender').value,
    };
    const data = await postJSON('/api/translate/en-to-leb', payload);
    document.getElementById('arabic-output').value = data.arabic_script;
    document.getElementById('translit-output').value = data.transliterated;
  } catch (err) {
    document.getElementById('en-error').textContent = err.message;
    setVisible('en-error', true);
  } finally {
    setVisible('en-loading', false);
  }
});

document.getElementById('translate-leb-btn').addEventListener('click', async () => {
  setVisible('leb-error', false);
  setVisible('leb-loading', true);
  document.getElementById('english-output').value = '';
  document.getElementById('source-arabic-output').value = '';
  try {
    const payload = {
      text: document.getElementById('leb-input').value,
      input_mode: document.getElementById('leb-mode').value,
    };
    const data = await postJSON('/api/translate/leb-to-en', payload);
    document.getElementById('english-output').value = data.english;
    document.getElementById('source-arabic-output').value = data.arabic_script;
  } catch (err) {
    document.getElementById('leb-error').textContent = err.message;
    setVisible('leb-error', true);
  } finally {
    setVisible('leb-loading', false);
  }
});
