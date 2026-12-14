const $ = selector => document.querySelector(selector);
const mobile = window.matchMedia('(max-width: 940px)');

function showMenu(open) {
  document.body.classList.toggle('open', open);
  $('#menu').setAttribute('aria-expanded', open);
}
$('#menu').onclick = () => showMenu(!document.body.classList.contains('open'));
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') showMenu(false);
});
document.addEventListener('click', event => {
  if (!event.target.closest('.masthead')) showMenu(false);
});
document.querySelectorAll('[data-show]').forEach(button => {
  button.onclick = () => document.getElementById(button.dataset.show).showModal();
});
document.querySelectorAll('[data-close]').forEach(button => {
  button.onclick = () => button.closest('dialog').close();
});
document.querySelectorAll('[data-confirm]').forEach(button => {
  button.onclick = () => confirm(button.dataset.confirm);
});
document.querySelectorAll('dialog').forEach(dialog => {
  dialog.onclick = event => {
    if (event.target === dialog && !dialog.matches(':hover')) dialog.close();
  };
});
document.querySelectorAll('.go').forEach(select => {
  select.onchange = () => window.location.assign(select.value);
});
document.querySelectorAll('.plot').forEach(button => {
  button.onclick = () => {
    const img = button.querySelector('img');
    $('#viewer img').src = img.src;
    $('#viewer img').alt = img.alt;
    $('#viewer h2').textContent = img.alt;
    $('#viewer').showModal();
  };
});
if ($('#eda')) {
  $('#eda').onchange = event => {
    const img = $('#eda-image');
    img.src = event.target.value;
    img.alt = event.target.selectedOptions[0].textContent;
    img.parentElement.setAttribute('aria-label', 'Enlarge ' + img.alt);
  };
}
if ($('#sample-picker')) {
  const picker = $('#sample-picker');
  const sample = $('#sample');

  function selectNode(key) {
    $('#node-select').value = key;
    picker.elements.node.value = key;
    document.querySelectorAll('[data-node]').forEach(button => {
      button.setAttribute('aria-pressed', button.dataset.node === key);
    });
    document.querySelectorAll('[data-meters]').forEach(section => {
      section.hidden = section.dataset.meters !== key;
    });
    $('.scale-key').hidden = key === 'S6' || key === 'S7';
  }

  $('#node-select').onchange = event => selectNode(event.target.value);
  document.querySelectorAll('[data-node]').forEach(button => {
    button.onclick = () => selectNode(button.dataset.node);
  });
  document.querySelectorAll('[data-scene]').forEach(button => {
    button.onclick = () => {
      const view = button.dataset.scene;
      $('.scene').dataset.view = view;
      picker.elements.view.value = view;
      document.querySelectorAll('[data-scene]').forEach(item => {
        item.setAttribute('aria-pressed', item === button);
      });
    };
  });
  document.querySelectorAll('[data-step]').forEach(button => {
    button.onclick = () => {
      sample.value = Number(sample.defaultValue) + Number(button.dataset.step);
      picker.requestSubmit();
    };
  });
  sample.onchange = () => {
    if (sample.checkValidity()) picker.requestSubmit();
    else sample.value = sample.defaultValue;
  };
  $('#metric').onchange = event => {
    document.querySelectorAll('.metric-value').forEach(cell => {
      cell.textContent = cell.dataset[event.target.value];
    });
  };
}
if ($('#preset')) {
  const samples = JSON.parse($('#examples').textContent);
  samples.original = JSON.parse($('#original').textContent);
  const form = $('#prediction-form');
  const resetEstimate = () => {
    $('#estimate').innerHTML = '<div class="waiting"><h3>Ready to estimate</h3><p>Run a prediction with your current readings.</p></div>';
  };
  $('#preset').onchange = event => {
    const sample = samples[event.target.value];
    if (!sample) return;
    Object.entries(sample).forEach(([name, value]) => form.elements[name].value = value);
    resetEstimate();
  };
  form.oninput = event => {
    if (event.target.id !== 'preset') {
      if (event.target.name !== 'model') $('#preset').value = '';
      resetEstimate();
    }
  };
  form.onsubmit = () => {
    if (!mobile.matches) form.action = form.action.split('#')[0];
  };
}
if ($('#training-form')) {
  $('#training-form').onsubmit = event => {
    if (event.submitter.value !== 'train') return;
    $('#training-status').textContent = 'Running five-fold validation, tuning and final evaluation. Keep this tab open.';
    event.submitter.classList.add('busy');
    event.submitter.textContent = 'Training in progress…';
    event.target.inert = true;
  };
  window.addEventListener('pageshow', event => {
    if (event.persisted && $('#training-form').inert) window.location.reload();
  });
}
