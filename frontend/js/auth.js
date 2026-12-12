/**
 * NeuroVision AI — Animated Sign In & Registration Controller
 * Verifies authentication strictly against server-side FastAPI sessions.
 */
'use strict';

(function () {
  const THEME_KEY = 'neurovision-theme-v3';
  const themeSelect = document.getElementById('theme-select');
  if (themeSelect) {
    const active = document.documentElement.dataset.theme || 'light';
    themeSelect.value = active;
    themeSelect.addEventListener('change', () => {
      const next = themeSelect.value;
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem(THEME_KEY, next); } catch {}
    });
  }

  // Check live server session rather than trusting local browser storage
  fetch('/auth/me', { credentials: 'same-origin' })
    .then((res) => {
      if (res.ok) window.location.replace('/');
    })
    .catch(() => {});

  const authWrapper = document.getElementById('auth-wrapper');
  const loginTrigger = document.querySelector('.login-trigger');
  const registerTrigger = document.querySelector('.register-trigger');
  const signinForm = document.getElementById('signin-form');
  const signupForm = document.getElementById('signup-form');
  const signinStatus = document.getElementById('signin-status');
  const signupStatus = document.getElementById('signup-status');

  function setStatus(el, msg, isSuccess = false) {
    if (!el) return;
    el.textContent = msg;
    el.classList.toggle('success', isSuccess);
  }

  if (registerTrigger && authWrapper) {
    registerTrigger.addEventListener('click', (e) => {
      e.preventDefault();
      setStatus(signinStatus, '');
      authWrapper.classList.add('toggled');
    });
  }

  if (loginTrigger && authWrapper) {
    loginTrigger.addEventListener('click', (e) => {
      e.preventDefault();
      setStatus(signupStatus, '');
      authWrapper.classList.remove('toggled');
    });
  }

  // Accessible Show/Hide Password toggles
  document.querySelectorAll('.toggle-pw').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = document.getElementById(btn.dataset.target);
      if (!target) return;
      const showing = target.type === 'text';
      target.type = showing ? 'password' : 'text';
      btn.setAttribute('aria-pressed', String(!showing));
      btn.setAttribute('aria-label', showing ? 'Show password' : 'Hide password');
    });
  });

  if (signinForm) {
    signinForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const username = document.getElementById('login-username').value.trim();
      const password = document.getElementById('login-password').value;

      if (!username || !password) {
        setStatus(signinStatus, 'Please enter both username and password.');
        return;
      }

      const btn = signinForm.querySelector('.submit-button');
      btn.disabled = true;
      setStatus(signinStatus, '');

      try {
        const res = await fetch('/auth/login', {
          method: 'POST',
          credentials: 'same-origin',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ username, password })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || 'Authentication failed.');
        }
        setStatus(signinStatus, 'Authenticated as ' + data.user.username + '! Launching…', true);
        window.location.replace('/');
      } catch (err) {
        setStatus(signinStatus, err.message);
        btn.disabled = false;
      }
    });
  }

  if (signupForm) {
    signupForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const username = document.getElementById('reg-username').value.trim();
      const email = document.getElementById('reg-email').value.trim();
      const password = document.getElementById('reg-password').value;

      if (!username || username.length < 2) {
        setStatus(signupStatus, 'Username must be at least 2 characters.');
        return;
      }
      if (!email || !email.includes('@')) {
        setStatus(signupStatus, 'Please enter a valid email address.');
        return;
      }
      if (!password || password.length < 4) {
        setStatus(signupStatus, 'Password must be at least 4 characters.');
        return;
      }

      const btn = signupForm.querySelector('.submit-button');
      btn.disabled = true;
      setStatus(signupStatus, '');

      try {
        const res = await fetch('/auth/register', {
          method: 'POST',
          credentials: 'same-origin',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ username, email, password })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || 'Registration failed.');
        }
        setStatus(signupStatus, 'Account created for ' + data.user.username + '! Launching…', true);
        window.location.replace('/');
      } catch (err) {
        setStatus(signupStatus, err.message);
        btn.disabled = false;
      }
    });
  }
})();
