#!/usr/bin/env python3
"""
Nuvio horror collection artwork generator — self-contained.

Run this from the root of the Kakashify/nuvio-assets checkout:

    python3 generate_assets.py

It writes 394 files into horror-subgenres/, horror-franchises/, horror-picks/
and logos/, matching the URLs in nuvio-collections-profile-patched.json exactly.
Nothing else in the repo is touched. Re-running reproduces identical files.
"""
import math, hashlib, os, re, sys, subprocess, urllib.request

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet",
                           "--break-system-packages", "numpy", "Pillow"])
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont, ImageFilter


# ------------------------------------------------------------------- fonts
GF = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
WANT = {"Cinzel.ttf": "cinzel/Cinzel%5Bwght%5D.ttf",
        "DMMono-Medium.ttf.ttf": "dmmono/DMMono-Medium.ttf"}
FALLBACK = {"Cinzel.ttf": ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
                           "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"],
            "DMMono-Medium.ttf.ttf": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                                      "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"]}


def ensure_fonts(d):
    os.makedirs(d, exist_ok=True)
    for name, path in WANT.items():
        dest = os.path.join(d, name)
        if os.path.exists(dest):
            continue
        try:
            urllib.request.urlretrieve(GF + path, dest)
            print("  font:", name)
        except Exception as e:
            for fb in FALLBACK[name]:
                if os.path.exists(fb):
                    import shutil
                    shutil.copy(fb, dest)
                    print("  font: %s -> system fallback (%s)" % (name, os.path.basename(fb)))
                    break
            else:
                sys.exit("could not obtain font %s: %s" % (name, e))


FONTS = "/home/claude/fonts/"

PALETTE = {
    "void":    (7, 8, 10),
    "ash":     (26, 29, 34),
    "bone":    (230, 225, 214),
    "sulphur": (217, 164, 65),
    "ember":   (168, 50, 31),
    "frost":   (157, 196, 206),
    "moss":    (122, 138, 106),
}


def seed_of(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- noise / fog
def _value_noise_3d(shape, res, rng):
    """Low-res random lattice upsampled smoothly. shape=(t,h,w) res=(rt,rh,rw)"""
    lattice = rng.random((res[0] + 1, res[1] + 1, res[2] + 1))
    lattice[-1] = lattice[0]  # wrap in time for a seamless loop
    t = np.linspace(0, res[0], shape[0], endpoint=False)
    y = np.linspace(0, res[1], shape[1], endpoint=False)
    x = np.linspace(0, res[2], shape[2], endpoint=False)
    T, Y, X = np.meshgrid(t, y, x, indexing="ij")
    ti, yi, xi = T.astype(int), Y.astype(int), X.astype(int)
    tf, yf, xf = T - ti, Y - yi, X - xi
    s = lambda a: a * a * (3 - 2 * a)  # smoothstep
    tf, yf, xf = s(tf), s(yf), s(xf)
    out = np.zeros(shape)
    for dt in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = ((tf if dt else 1 - tf) *
                     (yf if dy else 1 - yf) *
                     (xf if dx else 1 - xf))
                out += w * lattice[ti + dt, yi + dy, xi + dx]
    return out


def fog_stack(w, h, frames, seed, octaves=3, drift=0.0):
    """Seamless looping fog field in [0,1], shape (frames,h,w)."""
    rng = np.random.default_rng(seed)
    total = np.zeros((frames, h, w))
    amp, norm = 1.0, 0.0
    base = 3
    for o in range(octaves):
        r = (2, base * (2 ** o), max(2, int(base * (2 ** o) * w / h)))
        total += amp * _value_noise_3d((frames, h, w), r, rng)
        norm += amp
        amp *= 0.5
    total /= norm
    if drift:
        for i in range(frames):
            total[i] = np.roll(total[i], int(drift * i), axis=1)
    total -= total.min()
    total /= max(total.max(), 1e-6)
    return total


# ---------------------------------------------------------------- typography
_font_cache = {}


def font(name, size, weight=None, width=None):
    key = (name, size, weight, width)
    if key in _font_cache:
        return _font_cache[key]
    f = ImageFont.truetype(FONTS + name, size)
    axes = []
    try:
        for ax in f.get_variation_axes():
            n = ax["name"].decode() if isinstance(ax["name"], bytes) else ax["name"]
            if n == "Weight":
                axes.append(weight if weight else ax["default"])
            elif n == "Width":
                axes.append(width if width else ax["default"])
            else:
                axes.append(ax["default"])
        if axes:
            f.set_variation_by_axes(axes)
    except Exception:
        pass
    _font_cache[key] = f
    return f


def tracked(draw, xy, text, fnt, fill, tracking=0, anchor="ls"):
    """Draw text with manual letter-spacing. Returns total width."""
    widths = [draw.textlength(c, font=fnt) for c in text]
    total = sum(widths) + tracking * max(0, len(text) - 1)
    x, y = xy
    if anchor[0] == "m":
        x -= total / 2
    elif anchor[0] == "r":
        x -= total
    for c, cw in zip(text, widths):
        draw.text((x, y), c, font=fnt, fill=fill, anchor="l" + anchor[1])
        x += cw + tracking
    return total


def fit_lines(draw, text, fnt_name, max_w, size, weight, tracking):
    """Fit into <=2 lines. Tighten tracking before sacrificing type size, so the
    set keeps a consistent optical weight across a row of tiles."""
    words = text.split()
    for sz in range(size, 14, -2):
        f = font(fnt_name, sz, weight)
        for tf in (1.0, 0.6, 0.3, 0.12):
            trk = tracking * tf
            def wof(s):
                return sum(draw.textlength(c, font=f) for c in s) + trk * max(0, len(s) - 1)
            if wof(text) <= max_w:
                return [text], f, trk
            for split in range(1, len(words)):
                a, b = " ".join(words[:split]), " ".join(words[split:])
                if wof(a) <= max_w and wof(b) <= max_w:
                    return [a, b], f, trk
    return [text], font(fnt_name, 16, weight), tracking * 0.12


# ---------------------------------------------------------------- sigil marks
def draw_sigil(d, cx, cy, r, seed, accent, weight=3):
    """Parametric occult-plate mark: constrained grammar, unique per seed."""
    rng = np.random.default_rng(seed)
    a = accent

    def col(o):
        return (a[0], a[1], a[2], int(255 * o))

    # 1. outer ring — always present, anchors the family
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col(0.75), width=weight)

    # 2. inner ring (sometimes)
    if rng.random() < 0.7:
        ir = r * rng.uniform(0.52, 0.78)
        d.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], outline=col(0.35), width=max(1, weight - 1))

    # 3. radial spokes
    n = int(rng.choice([3, 4, 5, 6, 7, 8]))
    phase = rng.uniform(0, math.pi)
    inner = r * rng.uniform(0.0, 0.45)
    pts = []
    for i in range(n):
        th = phase + i * 2 * math.pi / n
        p0 = (cx + inner * math.cos(th), cy + inner * math.sin(th))
        p1 = (cx + r * math.cos(th), cy + r * math.sin(th))
        pts.append(p1)
        d.line([p0, p1], fill=col(0.55), width=weight)

    # 4. chord web connecting every k-th vertex (star polygon)
    if n >= 5 and rng.random() < 0.75:
        k = int(rng.choice([2, 3])) if n > 4 else 2
        for i in range(n):
            d.line([pts[i], pts[(i + k) % n]], fill=col(0.4), width=max(1, weight - 1))

    # 5. one heavy arc — the asymmetry that keeps it from feeling machine-made
    if rng.random() < 0.85:
        s = rng.uniform(0, 360)
        d.arc([cx - r * 1.22, cy - r * 1.22, cx + r * 1.22, cy + r * 1.22],
              s, s + rng.uniform(50, 130), fill=col(0.9), width=weight + 1)

    # 6. centre dot
    dr = r * 0.055
    d.ellipse([cx - dr, cy - dr, cx + dr, cy + dr], fill=col(0.9))


# ---------------------------------------------------------------- plate
def build_plate(w, h, title, code, accent, mode="poster", sigil=True):
    """Static foreground: frame rule, code, sigil, wordmark. RGBA at 2x then down."""
    S = 2
    W, H = w * S, h * S
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    bone = PALETTE["bone"]

    m = int(min(W, H) * 0.062)
    d.rectangle([m, m, W - m, H - m], outline=(*bone, 34), width=max(1, S))

    code_f = font("DMMono-Medium.ttf.ttf", int(H * (0.021 if mode == "poster" else 0.033)))
    tracked(d, (m + int(m * 0.55), m + int(m * 0.62)), code, code_f, (*bone, 150),
            tracking=int(H * 0.006), anchor="lt")

    if sigil:
        sy = H * (0.43 if mode == "poster" else 0.37)
        sr = min(W, H) * (0.195 if mode == "poster" else 0.185)
        draw_sigil(d, W / 2, sy, sr, seed_of(title), accent, weight=max(2, int(S * 1.6)))

    # wordmark
    max_w = W - 2 * m - int(m * 1.1)
    base_sz = int(H * (0.070 if mode == "poster" else 0.105))
    trk = int(H * (0.010 if mode == "poster" else 0.014))
    lines, f, trk = fit_lines(d, title.upper(), "Cinzel.ttf", max_w, base_sz, 700, trk)
    lh = f.size * 1.30
    by = H - m - int(m * 0.75) - (lh * (len(lines) - 1))
    for i, ln in enumerate(lines):
        tracked(d, (W / 2, by + i * lh), ln, f, (*bone, 248), tracking=trk, anchor="ms")

    # accent rule above the wordmark
    ry = by - lh * 0.78
    rw = W * 0.10
    d.line([(W / 2 - rw, ry), (W / 2 + rw, ry)], fill=(*accent, 205), width=max(2, S))

    return img.resize((w, h), Image.LANCZOS)


# ---------------------------------------------------------------- compositing
def render_frames(w, h, title, code, accent, frames=24, mode="poster", sigil=True):
    seed = seed_of(title)
    fw, fh = w // 3, h // 3
    fog = fog_stack(fw, fh, frames, seed, octaves=3, drift=0.6)
    glow = fog_stack(fw, fh, frames, seed + 77, octaves=1)

    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx - w / 2) / (w / 2)
    ny = (yy - h / 2) / (h / 2)
    vig = np.clip(1.0 - 0.72 * (nx ** 2 + ny ** 2) ** 0.85, 0, 1)

    plate = build_plate(w, h, title, code, accent, mode, sigil)
    void = np.array(PALETTE["void"], float)
    ash = np.array(PALETTE["ash"], float)
    acc = np.array(accent, float)
    rng = np.random.default_rng(seed)
    grain = np.zeros((h, w))

    out = []
    for i in range(frames):
        f = np.array(Image.fromarray((fog[i] * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), float) / 255
        g = np.array(Image.fromarray((glow[i] * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), float) / 255
        f = f ** 1.7

        bg = void[None, None, :] + (ash - void)[None, None, :] * f[..., None] * 3.4
        # accent bloom pooling in the lower third
        pool = np.clip((yy / h - 0.30) / 0.70, 0, 1) ** 2
        bg += acc[None, None, :] * (g * pool * 0.22)[..., None]
        bg *= vig[..., None]

        # film grain, gated to the shadows; held for 3 frames so WebP can compress it
        if i % 3 == 0:
            gr = rng.normal(0, 1, (h, w))
            grain = np.array(Image.fromarray(((gr * 40) + 128).clip(0, 255).astype(np.uint8))
                             .filter(ImageFilter.GaussianBlur(0.9)), float) - 128
        bg += grain[..., None] * (0.10 + 0.16 * (1 - f))[..., None]

        frame = Image.fromarray(bg.clip(0, 255).astype(np.uint8), "RGB")
        frame = Image.alpha_composite(frame.convert("RGBA"), plate).convert("RGB")
        out.append(frame)
    return out


def title_logo(w, h, title, accent):
    """Transparent wordmark for titleLogoUrl."""
    S = 3
    W, H = w * S, h * S
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    bone = PALETTE["bone"]
    trk = int(H * 0.030)
    lines, f, trk = fit_lines(d, title.upper(), "Cinzel.ttf", int(W * 0.94), int(H * 0.40), 700, trk)
    lh = f.size * 1.24
    total = lh * (len(lines) - 1)
    cy = H / 2 - total / 2 + f.size * 0.36
    for i, ln in enumerate(lines):
        tracked(d, (W / 2, cy + i * lh), ln, f, (*bone, 255), tracking=trk, anchor="ms")
    ry = cy + total + f.size * 0.52
    rw = W * 0.055
    d.line([(W / 2 - rw, ry), (W / 2 + rw, ry)], fill=(*accent, 230), width=max(2, S))
    img = img.resize((w, h), Image.LANCZOS)
    # soft dark halo so it stays legible over bright backdrops
    halo = img.filter(ImageFilter.GaussianBlur(4))
    hb = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    hb.putalpha(halo.getchannel("A").point(lambda v: int(v * 0.55)))
    return Image.alpha_composite(hb, img)


def save_webp_anim(frames, path, duration=95, quality=72):
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, quality=quality, method=4)


# ------------------------------------------------------------------- catalog
FULL = {
    "horror-subgenres": {
        "code": "SG",
        "accent": "sulphur",
        "mode": "poster",
        "titles": [
            "Slasher",
            "Supernatural",
            "Zombie",
            "Vampire",
            "Werewolf",
            "Found Footage",
            "Psychological",
            "Body Horror",
            "Folk Horror",
            "Cosmic / Lovecraftian",
            "Haunted House",
            "Demonic / Possession",
            "Witchcraft / Occult",
            "Creature Feature",
            "Gothic Horror",
            "Home Invasion",
            "Cannibal",
            "Serial Killer",
            "Whodunit"
        ]
    },
    "horror-franchises": {
        "code": "FR",
        "accent": "ember",
        "mode": "landscape",
        "titles": [
            "Saw",
            "The Conjuring Universe",
            "Halloween",
            "A Nightmare on Elm Street",
            "Friday the 13th",
            "Scream",
            "Insidious",
            "Evil Dead",
            "Hellraiser",
            "Child's Play",
            "Alien",
            "Final Destination",
            "Resident Evil",
            "The Purge",
            "It",
            "Annabelle",
            "Paranormal Activity",
            "Sinister"
        ]
    },
    "horror-picks": {
        "code": "PK",
        "accent": "frost",
        "mode": "poster",
        "titles": [
            "Best Rated",
            "Hidden Gems",
            "Scariest Ever",
            "Asian Horror",
            "J-Horror",
            "K-Horror",
            "Anime Horror",
            "A24 Horror",
            "Blumhouse",
            "Auteur Horror",
            "New & Updates",
            "Trending"
        ]
    }
}

LOGO_SETS = {
    "themes": {
        "accent": "moss",
        "titles": [
            "Mindfuck",
            "Plot Twists",
            "Heist",
            "Time Travel",
            "Superhero",
            "Zombies",
            "Apocalypse",
            "Serial Killer",
            "Whodunnit",
            "Time Loop",
            "Modern Horror",
            "Horror Classics",
            "Outer Space",
            "True Crime",
            "100% Rotten Tomatoes",
            "History & War",
            "Nature",
            "Stand-up Comedy",
            "Based on a True Story",
            "Nostalgic 80s & 90s",
            "RT Best of the 80s",
            "RT Best of the 90s",
            "RT Best of the 00s",
            "RT Best of the 10s",
            "Christmas",
            "Thanksgiving",
            "Underrated Gems",
            "Acclaimed Short Films",
            "Epics",
            "Quick Watches",
            "Feature-Length Docs"
        ]
    },
    "runtime": {
        "accent": "bone",
        "titles": [
            "Short (Under 90 min)",
            "Standard (90-120 min)",
            "Long (2-2.5 hrs)",
            "Epic (150 min+)"
        ]
    },
    "film-collections": {
        "accent": "sulphur",
        "titles": [
            "Marvel Cinematic Universe",
            "Harry Potter",
            "Lord of the Rings",
            "Star Wars",
            "The Hobbit",
            "James Bond",
            "Mission Impossible",
            "Indiana Jones",
            "Jurassic Park",
            "Fast & Furious",
            "John Wick",
            "The Matrix",
            "Die Hard",
            "Taken",
            "The Bourne",
            "Ocean's",
            "Mad Max",
            "Rambo",
            "The Expendables",
            "Kingsman",
            "The Avengers",
            "Captain America",
            "Iron Man",
            "Thor",
            "Guardians of the Galaxy",
            "Doctor Strange",
            "Black Panther",
            "Ant-Man",
            "Deadpool",
            "X-Men",
            "Wonder Woman",
            "Aquaman",
            "Spider-Man",
            "Superman",
            "Batman",
            "Star Trek",
            "Alien",
            "Terminator",
            "Predator",
            "Halloween",
            "Nightmare on Elm Street",
            "Saw",
            "Scream",
            "The Conjuring",
            "Scary Movie",
            "Planet of the Apes",
            "Transformers",
            "Hunger Games",
            "Maze Runner",
            "Pirates of the Caribbean",
            "Shrek",
            "Ice Age",
            "How to Train Your Dragon",
            "Despicable Me",
            "Minions",
            "Kung Fu Panda",
            "The Incredibles",
            "Toy Story",
            "Finding Nemo",
            "Dune",
            "The Godfather",
            "Avatar",
            "Knives Out",
            "Back to the Future",
            "Sherlock Holmes",
            "DC Universe"
        ]
    },
    "actors": {
        "accent": "bone",
        "titles": [
            "Tom Hanks",
            "Leonardo DiCaprio",
            "Denzel Washington",
            "Brad Pitt",
            "Tom Cruise",
            "Robert De Niro",
            "Adam Sandler",
            "Christian Bale",
            "Clint Eastwood",
            "Jim Carrey",
            "Johnny Depp",
            "Matt Damon",
            "Morgan Freeman",
            "Robert Downey Jr",
            "Ryan Gosling",
            "Ryan Reynolds",
            "Seth Rogen",
            "Will Ferrell",
            "Will Smith",
            "Pedro Pascal",
            "Timothée Chalamet",
            "Arnold Schwarzenegger",
            "Austin Butler",
            "Barry Keoghan",
            "Ben Stiller",
            "Benedict Cumberbatch",
            "Bill Murray",
            "Channing Tatum",
            "Chris Pratt",
            "Chuck Norris",
            "Cillian Murphy",
            "Daniel Craig",
            "Daniel Kaluuya",
            "Daniel Radcliffe",
            "Dev Patel",
            "Dwayne Johnson",
            "George Clooney",
            "Glen Powell",
            "Harrison Ford",
            "Hugh Jackman",
            "Idris Elba",
            "Jack Black",
            "Jackie Chan",
            "Jake Gyllenhaal",
            "Jamie Foxx",
            "Jason Statham",
            "Jeffrey Wright",
            "Jeremy Allen White",
            "John David Washington",
            "Jonah Hill",
            "Keanu Reeves",
            "Mahershala Ali",
            "Matthew McConaughey",
            "Michael B. Jordan",
            "Michael Herbig",
            "Nicolas Cage",
            "Oscar Isaac",
            "Owen Wilson",
            "Paul Mescal",
            "Paul Rudd",
            "Robin Williams",
            "Samuel L. Jackson",
            "Steve Carell",
            "Sylvester Stallone",
            "Tom Hardy",
            "Tom Holland",
            "Vin Diesel"
        ]
    },
    "actresses": {
        "accent": "bone",
        "titles": [
            "Margot Robbie",
            "Florence Pugh",
            "Angelina Jolie",
            "Zendaya",
            "Ana de Armas",
            "Anne Hathaway",
            "Anya Taylor-Joy",
            "Emily Blunt",
            "Emma Stone",
            "Halle Berry",
            "Jenna Ortega",
            "Jennifer Aniston",
            "Jennifer Lawrence",
            "Julia Roberts",
            "Katherine Heigl",
            "Lily Collins",
            "Melissa McCarthy",
            "Meryl Streep",
            "Michelle Yeoh",
            "Mila Kunis",
            "Millie Bobby Brown",
            "Natalie Portman",
            "Nicole Kidman",
            "Penélope Cruz",
            "Reese Witherspoon",
            "Sadie Sink",
            "Salma Hayek Pinault",
            "Sandra Bullock",
            "Sydney Sweeney",
            "Zoe Saldana"
        ]
    }
}

POSTER, LAND, HERO, LOGO = (400, 600), (640, 360), (1280, 720), (620, 180)


def slugify(s):
    s = s.replace("&", "and").replace("/", "-")
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return re.sub(r"-+", "-", s)


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)
    print("writing into", root)
    ensure_fonts(os.path.join(root, ".fontcache"))
    globals()["FONTS"] = os.path.join(root, ".fontcache") + "/"

    n = 0
    for slug, cfg in FULL.items():
        acc = PALETTE[cfg["accent"]]
        dims = POSTER if cfg["mode"] == "poster" else LAND
        for i, title in enumerate(cfg["titles"], 1):
            d = os.path.join(slug, slugify(title))
            os.makedirs(d, exist_ok=True)
            code = "%s \u00b7 %02d" % (cfg["code"], i)
            frames = render_frames(dims[0], dims[1], title, code, acc, 24, cfg["mode"])
            save_webp_anim(frames, d + "/focus.webp", duration=95, quality=68)
            frames[0].save(d + "/cover.webp", quality=88, method=4)
            hf = render_frames(HERO[0], HERO[1], title, code, acc, 1, "landscape", sigil=False)
            hf[0].save(d + "/hero.webp", quality=82, method=4)
            title_logo(LOGO[0], LOGO[1], title, acc).save(d + "/logo.webp", lossless=True)
            n += 4
            print("  %-22s %s" % (slug, title))

    for slug, cfg in LOGO_SETS.items():
        acc = PALETTE[cfg["accent"]]
        d = os.path.join("logos", slug)
        os.makedirs(d, exist_ok=True)
        for title in cfg["titles"]:
            title_logo(LOGO[0], LOGO[1], title, acc).save(
                os.path.join(d, slugify(title) + ".webp"), lossless=True)
            n += 1
        print("  logos/%-16s %d files" % (slug, len(cfg["titles"])))

    print("\ndone — %d files written" % n)
    print("now commit and push")


if __name__ == "__main__":
    main()
