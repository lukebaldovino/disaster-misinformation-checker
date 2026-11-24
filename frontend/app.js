import { checkClaim, ApiError } from './api.js';
import { renderAssessment } from './result-renderer.js';

 const hazardData = {
      typhoon: { title:'What to know about typhoons', desc:'A typhoon brings strong winds, heavy rain, floods, and storm surge. Warnings are issued by PAGASA and updated through the day, so read the latest bulletin, not a screenshot of an old one.', scale:'Wind signal ladder', rows:[['Signal 1','Minimal to minor threat','mint'],['Signal 2','Minor to moderate threat','yellow'],['Signal 3','Moderate to significant threat','peach'],['Signal 4','Significant to extreme threat','pink'],['Signal 5','Extreme threat to life and property','red']], ref:'Read the full definitions on PAGASA', url:'https://www.pagasa.dost.gov.ph/', image:'Typhoon track map or infographic', tips:null, phases:[['BEFORE','Follow PAGASA bulletins','Know your barangay evacuation center','Charge phones and power banks','Prepare your go-bag and documents'],['DURING','Stay indoors away from windows','Follow orders from your LGU','Avoid floodwater and fallen lines','Verify before you forward'],['AFTER','Wait for the all-clear','Check on neighbors safely','Report damage to your LGU','Boil or treat water if advised']], checklist:['Drinking water','Ready-to-eat food','First-aid kit','Flashlight and batteries','Radio','Important documents','Medicines','Whistle and cash'], myth:'Rumors we see every typhoon season', myths:['“Signal No. 5 was raised” — screenshots of old bulletins','“Dam gates will open at midnight” — unsigned notices','“Classes suspended” — posts not from the DepEd or your LGU'], referrer:'PAGASA' },
      flood: { title:'What to know about floods', desc:'Floods can rise quickly after heavy rain upstream. Old flood photos are often reposted as new, so check the date and place before you trust or share one.', scale:'Rainfall warning colors', rows:[['Yellow','Flooding is possible in low-lying areas','yellow'],['Orange','Flooding is threatening; be ready to leave','peach'],['Red','Serious flooding is expected; move when instructed','red']], ref:'Read the full definitions on PAGASA', url:'https://www.pagasa.dost.gov.ph/', image:'Flood-prone area or infographic', tips:[['Check the date','Look for the original post time. Many viral flood photos come from past typhoons.'],['Check the place','Match landmarks and signs to the area named in the caption.'],['Check your LGU','Evacuation orders come from your local government, not forwarded images.']], phases:[['BEFORE','Know if your area is flood-prone','Know your barangay evacuation center','Move valuables and documents up high','Charge phones and power banks'],['DURING','Move to higher ground early','Never wade or drive through floodwater','Turn off power if water enters','Follow local evacuation instructions'],['AFTER','Return only when your LGU says it is safe','Avoid contact with floodwater','Clean and disinfect the house','Watch for illness and report it']], checklist:['Drinking water','Ready-to-eat food','First-aid kit','Flashlight and batteries','Radio','Important documents','Medicines','Whistle and cash'], myth:'Rumors we see after heavy rain', myths:['Old flood photos reposted as today’s','“The whole city is evacuating” — posts with no LGU source','Unsigned dam or evacuation notices'], referrer:'PAGASA' },
      earthquake: { title:'What to know about earthquakes', desc:'Earthquakes strike without warning and cannot be predicted. Any post that names a date and time for a “big one” is false. PHIVOLCS reports each event after it happens.', scale:'Intensity scale', rows:[['Intensity I–III','Barely felt to weak shaking','mint'],['Intensity IV–V','Moderately strong to strong; objects move','yellow'],['Intensity VI–VII','Very strong to destructive; damage likely','pink'],['Intensity VIII+','Very destructive to devastating','red']], ref:'Read the full definitions on PHIVOLCS', url:'https://www.phivolcs.dost.gov.ph/', image:'Latest earthquake map or infographic', tips:[['Magnitude','One number for the energy released at the source. Every earthquake has a single magnitude.'],['Intensity','How strongly shaking is felt in a specific place. It differs from city to city.'],['Predictions','No agency can say when an earthquake will strike. “It will happen tomorrow” posts are false.']], phases:[['BEFORE','Check MGB hazard maps for your area','Know the nearest safe evacuation route','Do not build or dig at the foot of slopes','Agree on a family meeting place'],['DURING','Drop, cover and hold on','Stay away from windows and glass','If outside, move to an open area','If near the coast, move to high ground if shaking is strong or long'],['AFTER','Expect aftershocks','Check yourself and others for injury','Check for gas, power and structural damage','Follow PHIVOLCS and LGU advisories']], checklist:['Drinking water','Radio','First-aid kit','Flashlight and batteries','Whistle','Important documents','Medicines','Cash and sturdy shoes'], myth:'Rumors we see after heavy rain', myths:['Landslide photos from other countries labeled as local','“Entire barangay buried” — posts with no LGU source','“Evacuate now” notices with no signature or office'], referrer:'PHIVOLCS' },
      volcano: { title:'What to know about volcanoes', desc:'Volcano alert levels are set by PHIVOLCS and can change as activity changes. Always read the current alert level and danger-zone guidance for your volcano.', scale:'Alert levels', rows:[['Level 0','Normal','mint'],['Level 1','Abnormal, low-level unrest','lime'],['Level 2','Moderate unrest','yellow'],['Level 3','Relatively high unrest','peach'],['Level 4','Hazardous eruption is imminent','pink'],['Level 5','Hazardous eruption is underway','red']], ref:'Read the full alert level definitions on PHIVOLCS', url:'https://www.phivolcs.dost.gov.ph/', image:'Volcano danger-zone map', tips:[['Ashfall','Can harm lungs and eyes, collapse roofs and disrupt flights. Cover nose and mouth.'],['Lahar','Volcanic mud flows that follow rivers, even long after an eruption, especially in heavy rain.'],['Pyroclastic flows','Fast, extremely hot flows. Stay out of the danger zone set by PHIVOLCS.']], phases:[['BEFORE','Know your volcano and its danger zone','Know the evacuation route and center','Prepare masks and eye protection','Follow the PHIVOLCS alert level'],['DURING','Evacuate when ordered, do not wait','Wear a mask and eye protection in ashfall','Stay out of river channels','Keep windows and doors closed'],['AFTER','Return only when authorities allow','Avoid sweeping ash dry, wet it first','Clear ash from roofs safely','Keep following PHIVOLCS bulletins']], checklist:['N95 or dust masks','Goggles or eye protection','Drinking water','First-aid kit','Flashlight and batteries','Radio','Important documents','Medicines and cash'], myth:'Rumors we see during unrest', myths:['“Alert Level 5 raised” — screenshots of old bulletins','AI-generated eruption photos','“Explosion in 2 hours” — posts naming exact times'], referrer:'PHIVOLCS' },
      landslide: { title:'What to know about landslides', desc:'Landslides often follow days of heavy rain or a strong earthquake, and can happen with little warning. Learn the signs and whether your home sits on a risky slope.', scale:'Warning signs to watch for', rows:[['Ground','New cracks or unusual movement','yellow'],['Trees and poles','Leaning or shifting','peach'],['Water','Muddy streams, or springs that suddenly appear or dry','pink'],['Sound','Rumbling or cracking from the slope','red']], ref:'See landslide hazard maps from MGB', url:'https://mgb.gov.ph/', image:'Landslide susceptibility map', tips:[['Steep slopes','Homes at the foot or edge of a steep slope are most exposed after long rain.'],['Cut or stripped land','Slopes cut for roads or houses, or stripped of trees, hold less soil.'],['After long rain','Soil stays unstable for hours or days after the rain stops. Do not return early.']], phases:[['BEFORE','Know if your home is near a steep slope','Keep an evacuation route in mind','Watch for cracks after long rain','Follow local warnings'],['DURING','Leave at signs of movement, do not wait','Move sideways away from the path, not downhill','Avoid river valleys and gullies','Follow barangay evacuation orders'],['AFTER','Stay away from the slide area','Watch for more slides and flooding','Report broken utilities to your LGU','Seek first aid for anyone hurt']], checklist:['Drinking water','First-aid kit','Flashlight and batteries','Radio','Important documents','Medicines','Whistle','Cash and sturdy shoes'], myth:'Landslide rumors to check', myths:['Photos from another country labeled as local','“Entire barangay buried” — posts with no LGU source','Evacuation notices without a source or signature'], referrer:'MGB' }
    };

    const $ = (selector, root=document) => root.querySelector(selector);
    const $$ = (selector, root=document) => [...root.querySelectorAll(selector)];
    const modeButtons = $$('.claim-tab');
    const claimInput = $('#claim-input');
    modeButtons.forEach(button => button.addEventListener('click', () => {
      modeButtons.forEach(tab => { const selected = tab === button; tab.classList.toggle('selected', selected); tab.setAttribute('aria-selected', selected); });
      claimInput.focus();
    }));
    $$('.example-chip').forEach(chip => chip.addEventListener('click', () => { claimInput.value = chip.textContent; claimInput.focus(); }));

    $('#claim-form').addEventListener('submit', async event => {
      event.preventDefault();
      const claim = claimInput.value.trim();
      if (!claim) { $('#form-message').textContent = 'Enter a claim.'; claimInput.focus(); return; }
      $('#form-message').textContent = '';
      $('#result-view').hidden = true;
      const submitButton = $('.check-button');
      submitButton.disabled = true;
      claimInput.disabled = true;
      $('#loading-overlay').hidden = false;
      $('#loading-overlay').scrollTop = 0;
      try {
        const assessment = await checkClaim(claim);
        renderAssessment(assessment);
        $('#result-title').focus();
        $('#result-view').scrollIntoView({behavior:'smooth', block:'start'});
      } catch (error) {
        const message = error instanceof ApiError
          ? error.message
          : 'The claim could not be checked right now. Please try again.';
        $('#form-message').textContent = message;
        claimInput.focus();
      } finally {
        $('#loading-overlay').hidden = true;
        submitButton.disabled = false;
        claimInput.disabled = false;
      }
    });
    $('#copy-verdict').addEventListener('click', async () => { const text = `${$('#result-title').textContent}: ${$('#verdict-copy').textContent}`; try { await navigator.clipboard.writeText(text); $('#copy-verdict').textContent = 'Copied'; } catch { $('#copy-verdict').textContent = text; } });
    $('#share-result').addEventListener('click', async () => { try { await navigator.clipboard.writeText(location.href.split('#')[0] + '#result-view'); $('#share-result').textContent = 'Link copied'; } catch { location.hash = 'result-view'; } });
    $('#save-result').addEventListener('click', () => window.print());

    const checks = $$('.check-item');
    let activeFilter = 'all';
    function filterChecks() {
      const term = $('#check-search').value.trim().toLowerCase();
      let visible = 0;
      checks.forEach(item => { const matchesFilter = activeFilter === 'all' || item.dataset.verdict === activeFilter; const matchesText = item.textContent.toLowerCase().includes(term); item.hidden = !(matchesFilter && matchesText); if (!item.hidden) visible++; });
      $('#empty-checks').hidden = visible > 0;
    }
    $$('.filter-chip').forEach(button => button.addEventListener('click', () => { activeFilter = button.dataset.filter; $$('.filter-chip').forEach(chip => chip.classList.toggle('active', chip === button)); filterChecks(); }));
    $('#check-search').addEventListener('input', filterChecks);
    $('#load-more').addEventListener('click', event => { event.currentTarget.textContent = 'You’re viewing all sample checks'; event.currentTarget.disabled = true; });

    function renderHazard(key) {
      const data = hazardData[key];
      $('#hazard-badge').textContent = key.toUpperCase(); $('#hazard-heading').textContent = data.title; $('#hazard-description').textContent = data.desc; $('#scale-heading').textContent = data.scale; $('#map-label').textContent = data.image; const tipPanel = $('#tip-panel'); tipPanel.hidden = !data.tips; $('#tip-heading').textContent = ({flood:'Before you trust a flood photo', earthquake:'Magnitude, intensity and predictions', volcano:'Know the volcano hazards', landslide:'Where the risk is higher'})[key] || ''; $('#agency-reference-label').textContent = data.ref; $('#agency-reference').href = data.url; $('#checklist-heading').textContent = key === 'earthquake' || key === 'volcano' ? `${key[0].toUpperCase()+key.slice(1)}-ready checklist` : 'Go-bag checklist'; $('#myth-heading').textContent = data.myth;
      $('#scale-list').innerHTML = data.rows.map(row => `<div class="scale-row scale-${row[2]}"><b>${row[0]}</b><span>${row[1]}</span></div>`).join('');
      $('#tip-grid').innerHTML = (data.tips || []).map(tip => `<article><h4>${tip[0]}</h4><p>${tip[1]}</p></article>`).join('');
      $('#phase-grid').innerHTML = data.phases.map((phase, index) => `<article class="phase-card"><div class="phase-title"><b>${index+1}</b><h4>${phase[0]}</h4></div><ul>${phase.slice(1).map(line=>`<li>${line}</li>`).join('')}</ul></article>`).join('');
      $('#checklist-items').innerHTML = data.checklist.map(item => `<label><input type="checkbox"><span>${item}</span></label>`).join('');
      $('#myth-list').innerHTML = data.myths.map(myth => `<li>${myth}</li>`).join('');
    }
    $$('.hazard-tab').forEach(button => button.addEventListener('click', () => { $$('.hazard-tab').forEach(tab => { const selected = tab === button; tab.classList.toggle('selected', selected); tab.setAttribute('aria-selected', selected); }); renderHazard(button.dataset.hazard); }));
    renderHazard('typhoon');
    $('#print-checklist').addEventListener('click', () => window.print());

    const menuButton = $('.menu-toggle');
    const primaryNav = $('#primary-nav');
    const navLinks = $$('.primary-nav .nav-link');
    const moveNavLine = link => { if (!link) return; const linkRect = link.getBoundingClientRect(); const navRect = primaryNav.getBoundingClientRect(); primaryNav.style.setProperty('--nav-line-left', `${linkRect.left - navRect.left}px`); primaryNav.style.setProperty('--nav-line-width', `${linkRect.width}px`); };
    const activeNavLink = () => $('.primary-nav .nav-link.active');
    moveNavLine(activeNavLink());
    const updateNavForScroll = () => {
      const scrollPosition = window.scrollY + $('.site-header').offsetHeight + 40;
      let currentLink = navLinks[0];
      navLinks.forEach(link => { const section = document.querySelector(link.getAttribute('href')); if (section && section.offsetTop <= scrollPosition) currentLink = link; });
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) currentLink = navLinks[navLinks.length - 1];
      navLinks.forEach(link => link.classList.toggle('active', link === currentLink));
      moveNavLine(currentLink);
    };
    window.addEventListener('scroll', updateNavForScroll, { passive: true });
    updateNavForScroll();
    primaryNav.addEventListener('mouseover', event => { const link = event.target.closest('.nav-link'); if (link && primaryNav.contains(link)) moveNavLine(link); });
    primaryNav.addEventListener('mouseleave', () => moveNavLine(activeNavLink()));
    window.addEventListener('resize', () => moveNavLine(activeNavLink()));
    menuButton.addEventListener('click', () => { const open = menuButton.getAttribute('aria-expanded') !== 'true'; menuButton.setAttribute('aria-expanded', open); primaryNav.classList.toggle('nav-open', open); if (open) moveNavLine(activeNavLink()); });
    navLinks.forEach(link => link.addEventListener('click', () => { navLinks.forEach(item => item.classList.toggle('active', item === link)); moveNavLine(link); menuButton.setAttribute('aria-expanded','false'); primaryNav.classList.remove('nav-open'); }));