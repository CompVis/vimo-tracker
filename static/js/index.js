window.HELP_IMPROVE_VIDEOJS = false;

// More Research Dropdown Functionality
function toggleMoreWorks() {
    const dropdown = document.getElementById('moreWorksDropdown');
    const button = document.querySelector('.more-works-btn');

    if (!dropdown || !button) {
        return;
    }

    if (dropdown.classList.contains('show')) {
        dropdown.classList.remove('show');
        button.classList.remove('active');
        button.setAttribute('aria-expanded', 'false');
    } else {
        dropdown.classList.add('show');
        button.classList.add('active');
        button.setAttribute('aria-expanded', 'true');
    }
}

// Close dropdown when clicking outside
document.addEventListener('click', function(event) {
    const container = document.querySelector('.more-works-container');
    const dropdown = document.getElementById('moreWorksDropdown');
    const button = document.querySelector('.more-works-btn');

    if (!container || !dropdown || !button) {
        return;
    }

    if (container && !container.contains(event.target)) {
        dropdown.classList.remove('show');
        button.classList.remove('active');
        button.setAttribute('aria-expanded', 'false');
    }
});

// Close dropdown on escape key
document.addEventListener('keydown', function(event) {
    if (event.key === 'Escape') {
        const dropdown = document.getElementById('moreWorksDropdown');
        const button = document.querySelector('.more-works-btn');
        if (!dropdown || !button) {
            return;
        }
        dropdown.classList.remove('show');
        button.classList.remove('active');
        button.setAttribute('aria-expanded', 'false');
    }
});

// Copy BibTeX to clipboard
function copyBibTeX() {
    const bibtexElement = document.getElementById('bibtex-code');
    const button = document.querySelector('.copy-bibtex-btn');
    const copyText = button.querySelector('.copy-text');
    
    if (bibtexElement) {
        navigator.clipboard.writeText(bibtexElement.textContent).then(function() {
            // Success feedback
            button.classList.add('copied');
            copyText.textContent = 'Cop';
            
            setTimeout(function() {
                button.classList.remove('copied');
                copyText.textContent = 'Copy';
            }, 2000);
        }).catch(function(err) {
            console.error('Failed to copy: ', err);
            // Fallback for older browsers
            const textArea = document.createElement('textarea');
            textArea.value = bibtexElement.textContent;
            document.body.appendChild(textArea);
            textArea.select();
            document.execCommand('copy');
            document.body.removeChild(textArea);
            
            button.classList.add('copied');
            copyText.textContent = 'Cop';
            setTimeout(function() {
                button.classList.remove('copied');
                copyText.textContent = 'Copy';
            }, 2000);
        });
    }
}

// Scroll to top functionality
function scrollToTop() {
    window.scrollTo({
        top: 0,
        behavior: 'smooth'
    });
}

// Show/hide scroll to top button
window.addEventListener('scroll', function() {
    const scrollButton = document.querySelector('.scroll-to-top');
    if (window.pageYOffset > 300) {
        scrollButton.classList.add('visible');
    } else {
        scrollButton.classList.remove('visible');
    }
});

// Video carousel autoplay when in view
function setupVideoCarouselAutoplay() {
    const carouselVideos = document.querySelectorAll('.results-carousel video');
    
    if (carouselVideos.length === 0) return;
    
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            const video = entry.target;
            if (entry.isIntersecting) {
                // Video is in view, play it
                video.play().catch(e => {
                    // Autoplay failed, probably due to browser policy
                    console.log('Autoplay prevented:', e);
                });
            } else {
                // Video is out of view, pause it
                video.pause();
            }
        });
    }, {
        threshold: 0.5 // Trigger when 50% of the video is visible
    });
    
    carouselVideos.forEach(video => {
        observer.observe(video);
    });
}

// Video robustness (Safari).
// 1) Safari only plays an MP4 from a server that answers byte-range requests; if a video fails to load, fetch it once
//    in full and play it from a blob: URL instead (no range requests needed). Where loading works this never runs.
// 2) If autoplay is refused (e.g. iPhone Low Power Mode), show a play button over the video instead of a frozen frame.
function videoSource(video) {
    const source = video.querySelector('source');
    return video.getAttribute('src') || (source && source.getAttribute('src')) || '';
}

function blobFallback(video) {
    const src = videoSource(video);
    if (!src || src.startsWith('blob:') || video.dataset.blobFor === src) return Promise.resolve(false);
    video.dataset.blobFor = src;
    return fetch(src).then(r => {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.blob();
    }).then(blob => {
        if (videoSource(video) !== src) return false;  // the page switched to another clip meanwhile
        if (video._blobUrl) URL.revokeObjectURL(video._blobUrl);
        video._blobUrl = URL.createObjectURL(new Blob([blob], { type: 'video/mp4' }));
        video.dataset.blobFor = video._blobUrl;
        video.setAttribute('src', video._blobUrl);
        video.load();
        return true;
    }).catch(() => false);
}

function installVideoFallbacks() {
    document.addEventListener('error', (event) => {
        const el = event.target;
        const video = el.tagName === 'VIDEO' ? el : (el.tagName === 'SOURCE' ? el.parentElement : null);
        if (!video) return;
        blobFallback(video).then(ok => {
            if (ok && video.dataset.wantPlay === '1') playVideo(video);
        });
    }, true);
}

function playVideo(video) {
    video.dataset.wantPlay = '1';
    const promise = video.play();
    if (!promise) return;
    promise.then(() => setPlayPrompt(video, false)).catch(err => {
        if (err && err.name === 'NotAllowedError') setPlayPrompt(video, true);
    });
}

function setPlayPrompt(video, show) {
    const host = video.closest('[data-play-host]');
    if (!host) return;
    let button = host.querySelector('.play-prompt');
    if (!button && show) {
        button = document.createElement('button');
        button.type = 'button';
        button.className = 'play-prompt';
        button.setAttribute('aria-label', 'Play video');
        button.innerHTML = '&#9654;';
        button.addEventListener('click', () => {
            const target = host.querySelector('video.is-active') || host.querySelector('video');
            target.play().then(() => setPlayPrompt(target, false)).catch(() => {});
        });
        host.appendChild(button);
    }
    if (button) button.hidden = !show;
}

// Sample player at the top: one clip at a time, advances to the next when a clip ends,
// thumbnails jump to a clip and show its progress, pauses while scrolled out of view.
function setupSamplePlayer() {
    const player = document.getElementById('sample-player');
    if (!player) return;
    const videos = Array.from(player.querySelectorAll('.sample-video'));
    const thumbs = Array.from(player.querySelectorAll('.sample-thumb'));
    const title = player.querySelector('.sample-title');
    const stage = player.querySelector('.sample-stage');
    let current = 0;
    let inView = true;

    function play(video) {
        if (!inView) return;
        playVideo(video);
    }

    function show(index) {
        index = (index + videos.length) % videos.length;
        const previous = videos[current];
        previous.pause();
        thumbs[current].style.removeProperty('--progress');
        current = index;
        const video = videos[current];
        videos.forEach((v, i) => v.classList.toggle('is-active', i === current));
        thumbs.forEach((t, i) => {
            t.classList.toggle('is-active', i === current);
            t.setAttribute('aria-pressed', i === current ? 'true' : 'false');
        });
        title.textContent = video.dataset.title;
        // baseline labels start where the right column starts (ours width / total width)
        stage.style.setProperty('--split', video.dataset.split || '67.1');
        plays = 0;
        video.preload = 'auto';
        video.currentTime = 0;
        play(video);
        const next = videos[(current + 1) % videos.length];
        next.preload = 'auto';
    }

    let plays = 0;
    videos.forEach((video, i) => {
        // short clips play data-repeat times before the player moves on
        video.addEventListener('ended', () => {
            if (i !== current) return;
            plays += 1;
            if (plays < Number(video.dataset.repeat || 1)) {
                video.currentTime = 0;
                play(video);
            } else {
                show(current + 1);
            }
        });
        video.addEventListener('timeupdate', () => {
            if (i !== current || !video.duration) return;
            thumbs[i].style.setProperty('--progress', (100 * video.currentTime / video.duration) + '%');
        });
    });
    thumbs.forEach((thumb, i) => thumb.addEventListener('click', () => show(i)));
    player.querySelector('.sample-nav.is-prev').addEventListener('click', () => show(current - 1));
    player.querySelector('.sample-nav.is-next').addEventListener('click', () => show(current + 1));

    new IntersectionObserver((entries) => {
        inView = entries[0].isIntersecting;
        if (inView) play(videos[current]);
        else videos[current].pause();
    }, { threshold: 0.25 }).observe(player.querySelector('.sample-stage'));

    show(0);
}

// TL;DR plot: the plot's axes frame starts at the cap height of the "TL;DR" heading and the figure ends at the bottom
// of the last bullet's text (if the column is wide enough; otherwise the plot fills the column width).
function capTop(el) {
    // top of the capital letters: the text's content-area top plus (font ascent - cap height)
    const range = document.createRange();
    range.selectNodeContents(el);
    const rect = range.getClientRects()[0];
    const style = getComputedStyle(el);
    const ctx = document.createElement('canvas').getContext('2d');
    ctx.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    const m = ctx.measureText('T');
    const gap = (m.fontBoundingBoxAscent !== undefined)
        ? m.fontBoundingBoxAscent - m.actualBoundingBoxAscent
        : 0.24 * parseFloat(style.fontSize);
    return rect.top + gap;
}

function alignTldrPlot() {
    const heading = document.querySelector('.tldr-text .title');
    const list = document.querySelector('.tldr-text ul');
    const col = document.querySelector('.tldr-plot-col');
    const img = col && col.querySelector('.tldr-plot');
    if (!heading || !list || !img || !img.naturalWidth) return;
    if (window.innerWidth <= 768) {
        img.style.height = '';
        img.style.width = '';
        col.style.paddingTop = '';
        return;
    }
    const top = Number(img.dataset.frameTop || 0);
    const bottom = Number(img.dataset.contentBottom || 1);
    const aspect = img.naturalWidth / img.naturalHeight;
    const items = list.querySelectorAll('li');
    function textSpan() {
        const last = document.createRange();
        last.selectNodeContents(items[items.length - 1]);
        const rects = last.getClientRects();
        return [capTop(heading), rects[rects.length - 1].bottom];
    }
    // the text column has a fixed width, so its height does not depend on the plot: one pass
    const [y0, y1] = textSpan();
    const room = col.clientWidth - parseFloat(getComputedStyle(col).paddingLeft) -
        parseFloat(getComputedStyle(col).paddingRight);
    const h = Math.min((y1 - y0) / (bottom - top), room / aspect);  // too narrow: as large as fits
    img.style.height = h + 'px';
    img.style.width = (h * aspect) + 'px';
    col.style.paddingTop = '0px';
    const offset = textSpan()[0] - img.getBoundingClientRect().top - top * h;
    col.style.paddingTop = (parseFloat(getComputedStyle(col).paddingTop) + offset) + 'px';
}

function setupTldrPlot() {
    const img = document.querySelector('.tldr-plot');
    if (!img) return;
    if (img.complete) alignTldrPlot();
    img.addEventListener('load', alignTldrPlot);
    window.addEventListener('resize', alignTldrPlot);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(alignTldrPlot);
}

// Qualitative comparison: each clip is one video with all trackers in a grid (data-cols, data-pw, data-ph, data-gap;
// panel 0 is VimoTracker). Two canvases show VimoTracker and the selected baseline from that one video, so both stay
// frame-synchronous and switching baselines needs no new download.
function setupComparison() {
    const root = document.getElementById('compare');
    if (!root) return;
    const video = root.querySelector('.compare-source');
    const crop = root.querySelector('.compare-crop');
    const canvas = root.querySelector('.compare-canvas');
    const panes = Array.from(root.querySelectorAll('.compare-pane'));
    const baselineLabel = root.querySelector('.compare-label.is-baseline');
    const title = root.querySelector('.compare-title');
    const note = root.querySelector('.compare-note');
    const clips = Array.from(root.querySelectorAll('.compare-thumb'));
    const chips = Array.from(root.querySelectorAll('.compare-chip'));
    const playButton = root.querySelector('.compare-play');
    const seek = root.querySelector('.compare-seek');
    const timeLabel = root.querySelector('.compare-time');
    let seeking = false;
    let resumeAfterSeek = false;
    let layout = null;
    let baseline = 1;
    let inView = false;
    let userPaused = false;

    // Both panels share the stage width; tall (portrait) clips are capped in height and get narrower panels instead.
    // The left panel shows the grid video itself, scaled so its first panel (VimoTracker) fills the frame (Safari only
    // decodes videos that are visible); the right panel is a canvas drawn from the same video, so both stay in sync.
    function sizePanes() {
        if (!layout) return;
        const dpr = window.devicePixelRatio || 1;
        const stage = root.querySelector('.compare-stage');
        const stacked = window.innerWidth <= 768;
        const gap = parseFloat(getComputedStyle(stage).columnGap) || 0;
        const avail = stacked ? stage.clientWidth : (stage.clientWidth - gap) / 2;
        const maxHeight = Math.min(480, window.innerHeight * 0.6);
        const width = Math.min(avail, maxHeight * layout.pw / layout.ph);
        const scale = width / layout.pw;
        panes.forEach(p => { p.style.width = width + 'px'; });
        crop.style.aspectRatio = layout.pw + ' / ' + layout.ph;
        video.style.width = (layout.width * scale) + 'px';
        video.style.height = (layout.height * scale) + 'px';
        canvas.style.aspectRatio = layout.pw + ' / ' + layout.ph;
        canvas.width = Math.min(Math.round(width * dpr), layout.pw);
        canvas.height = Math.round(canvas.width * layout.ph / layout.pw);
    }

    function draw() {
        if (!layout || video.readyState < 2) return;
        const col = baseline % layout.cols;
        const row = Math.floor(baseline / layout.cols);
        const sx = col * (layout.pw + layout.gap);
        const sy = row * (layout.ph + layout.gap);
        canvas.getContext('2d').drawImage(video, sx, sy, layout.pw, layout.ph, 0, 0, canvas.width, canvas.height);
    }

    function updateTimeline() {
        const d = video.duration;
        if (!d || !isFinite(d)) return;
        if (!seeking) seek.value = Math.round(1000 * video.currentTime / d);
        timeLabel.textContent = video.currentTime.toFixed(1) + ' / ' + d.toFixed(1) + ' s';
    }

    function loop() {
        draw();
        updateTimeline();
        if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(loop);
        else requestAnimationFrame(loop);
    }

    function updatePlay() {
        const playing = !video.paused;
        playButton.setAttribute('aria-label', playing ? 'Pause' : 'Play');
        playButton.querySelector('.compare-play-icon').textContent = playing ? '❚❚' : '▶';
    }

    function play() {
        if (inView && !userPaused) playVideo(video);
    }

    function selectClip(i) {
        const b = clips[i];
        clips.forEach((t, j) => {
            t.classList.toggle('is-active', j === i);
            t.setAttribute('aria-pressed', j === i ? 'true' : 'false');
        });
        layout = {cols: +b.dataset.cols, pw: +b.dataset.pw, ph: +b.dataset.ph, gap: +b.dataset.gap,
                  width: +b.dataset.width, height: +b.dataset.height};
        title.textContent = b.dataset.title;
        note.innerHTML = b.dataset.note || '';
        note.hidden = !b.dataset.note;
        video.setAttribute('src', b.dataset.src);
        video.load();
        sizePanes();
        play();
    }

    function selectBaseline(k) {
        baseline = k;
        chips.forEach(c => {
            const on = +c.dataset.k === k;
            c.classList.toggle('is-active', on);
            c.setAttribute('aria-pressed', on ? 'true' : 'false');
        });
        baselineLabel.textContent = chips.find(c => +c.dataset.k === k).textContent;
        draw();
    }

    clips.forEach((b, i) => b.addEventListener('click', () => selectClip(i)));
    chips.forEach(c => c.addEventListener('click', () => selectBaseline(+c.dataset.k)));
    playButton.addEventListener('click', () => {
        if (video.paused) { userPaused = false; playVideo(video); }
        else { userPaused = true; video.pause(); }
    });
    video.addEventListener('play', updatePlay);
    video.addEventListener('pause', updatePlay);
    video.addEventListener('loadeddata', draw);
    video.addEventListener('seeked', () => { draw(); updateTimeline(); });
    video.addEventListener('loadedmetadata', updateTimeline);
    // Scrubbing: pause while dragging, then continue if it was playing
    seek.addEventListener('pointerdown', () => { seeking = true; resumeAfterSeek = !video.paused; video.pause(); });
    seek.addEventListener('input', () => {
        if (!video.duration) return;
        if (!seeking) { seeking = true; resumeAfterSeek = !video.paused; video.pause(); }
        video.currentTime = seek.value / 1000 * video.duration;
    });
    seek.addEventListener('change', () => {
        seeking = false;
        if (resumeAfterSeek && !userPaused) playVideo(video);
        updateTimeline();
    });
    window.addEventListener('resize', () => { sizePanes(); draw(); });
    new IntersectionObserver((entries) => {
        inView = entries[0].isIntersecting;
        if (inView) play(); else video.pause();
    }, { threshold: 0.2 }).observe(root.querySelector('.compare-stage'));

    selectClip(0);
    selectBaseline(1);
    loop();
}

installVideoFallbacks();

$(document).ready(function() {
    setupSamplePlayer();
    setupTldrPlot();
    setupComparison();

    // Check for click events on the navbar burger icon

    var options = {
		slidesToScroll: 1,
		slidesToShow: 1,
		loop: true,
		infinite: true,
		autoplay: false,
		autoplaySpeed: 5000,
    }

	// Initialize all div with carousel class
    var carousels = bulmaCarousel.attach('.carousel', options);
	
    bulmaSlider.attach();
    
    // Setup video autoplay for carousel
    setupVideoCarouselAutoplay();

})
