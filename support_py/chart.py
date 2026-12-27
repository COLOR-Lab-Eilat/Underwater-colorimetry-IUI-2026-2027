"""Color charts in photos (Lab 1): Python versions of clickChartMask,
getPatchValues, getPatchMean, getChartRGBvalues, getChartXYZvalues, getlincam,
linearizeRGB, whiteBalance, plotLinearization and makeChartMask.

Each function follows the MATLAB function of the same name in the Support
folder.

Underwater Colorimetry Course @ IUI Eilat
"""
import base64
import json
import sys

import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from .utils import Struct, _as_float


__all__ = [
    "clickChartMask",
    "makeChartMask",
    "getPatchMean",
    "getPatchValues",
    "getChartRGBvalues",
    "getChartXYZvalues",
    "getlincam",
    "linearizeRGB",
    "whiteBalance",
    "plotLinearization",
]


# ---------------------------------------------------------------------------
# Collecting mouse clicks
# ---------------------------------------------------------------------------
_PICK_JS = r"""
window.uwcPickPoints = function (args) {
  return new Promise(function (resolve) {
    document.querySelectorAll('.uwc-pick').forEach(function (el) { el.remove(); });
    var root = document.createElement('div');
    root.className = 'uwc-pick';
    root.style.fontFamily = 'sans-serif';
    var title = document.createElement('div');
    // Two-line title area: the image keeps its position when the title wraps
    title.style.cssText = 'font-size:17px;font-weight:bold;margin:6px 0;color:#111;background:#fff;padding:2px 4px;line-height:1.3;min-height:2.6em;';
    var undo = document.createElement('button');
    undo.textContent = 'Undo last click';
    undo.style.cssText = 'font-size:14px;margin:0 0 6px 0;padding:3px 10px;';
    var canvas = document.createElement('canvas');
    canvas.style.cssText = 'display:block;cursor:crosshair;outline:none;';
    canvas.tabIndex = 0;
    root.appendChild(title); root.appendChild(undo); root.appendChild(canvas);
    document.body.appendChild(root);

    var n = args.titles.length, points = [], done = false;
    var img = new Image();
    var scale = 1, ctx = canvas.getContext('2d');

    function fitFrame() {
      try { google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); } catch (e) {}
    }
    function draw() {
      var dpr = window.devicePixelRatio || 1;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.drawImage(img, 0, 0, args.width * scale, args.height * scale);
      for (var k = 0; k < points.length; k++) {
        var px = (points[k][0] - 0.5) * scale, py = (points[k][1] - 0.5) * scale;
        if (args.kind === 'patches') {
          var h = args.half * scale;
          ctx.fillStyle = 'rgba(0,255,0,0.4)'; ctx.strokeStyle = 'rgb(0,255,0)'; ctx.lineWidth = 1.5;
          ctx.fillRect(px - h, py - h, 2 * h, 2 * h); ctx.strokeRect(px - h, py - h, 2 * h, 2 * h);
        } else if (args.kind === 'patchCorners') {
          ctx.strokeStyle = 'rgb(0,255,0)'; ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.moveTo(px - 6, py); ctx.lineTo(px + 6, py);
          ctx.moveTo(px, py - 6); ctx.lineTo(px, py + 6); ctx.stroke();
          if (k % 4 === 3) {
            // Fourth corner of a patch: paint the area between its corners, taken in order around their center
            var quad = [], cx = 0, cy = 0;
            for (var j = k - 3; j <= k; j++) {
              quad.push([(points[j][0] - 0.5) * scale, (points[j][1] - 0.5) * scale]);
              cx += quad[quad.length - 1][0] / 4; cy += quad[quad.length - 1][1] / 4;
            }
            quad.sort(function (a, b) { return Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx); });
            ctx.fillStyle = 'rgba(0,255,0,0.4)';
            ctx.beginPath(); ctx.moveTo(quad[0][0], quad[0][1]);
            for (var q = 1; q < 4; q++) { ctx.lineTo(quad[q][0], quad[q][1]); }
            ctx.closePath(); ctx.fill(); ctx.stroke();
          }
        } else {
          ctx.strokeStyle = 'yellow'; ctx.lineWidth = 2;
          ctx.beginPath(); ctx.moveTo(px - 9, py); ctx.lineTo(px + 9, py);
          ctx.moveTo(px, py - 9); ctx.lineTo(px, py + 9); ctx.stroke();
          ctx.fillStyle = 'yellow'; ctx.font = 'bold 16px sans-serif';
          ctx.fillText(String(k + 1), px + 10, py + 5);
        }
      }
      title.textContent = done ? args.doneText : args.titles[points.length];
    }
    function undoLast() {
      if (done || points.length === 0) { return; }
      points.pop(); draw();
    }
    function finish() {
      done = true; draw();
      undo.disabled = true; canvas.style.cursor = 'default';
      document.removeEventListener('keydown', onKey);
      resolve(points);
    }
    function onKey(e) {
      if (e.key === 'Backspace') { e.preventDefault(); undoLast(); }
    }
    canvas.addEventListener('click', function (e) {
      if (done) { return; }
      var box = canvas.getBoundingClientRect();
      var x = (e.clientX - box.left) / scale + 0.5, y = (e.clientY - box.top) / scale + 0.5;
      points.push([x, y]);
      if (points.length >= n) { finish(); } else { draw(); }
    });
    canvas.addEventListener('contextmenu', function (e) { e.preventDefault(); undoLast(); });
    undo.addEventListener('click', undoLast);
    document.addEventListener('keydown', onKey);

    img.onload = function () {
      var room = Math.max(300, (document.documentElement.clientWidth || 1000) - 24);
      scale = Math.min(room / args.width, args.maxHeight / args.height);
      var w = Math.round(args.width * scale), h = Math.round(args.height * scale);
      scale = w / args.width;
      var dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
      canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
      draw(); fitFrame(); canvas.focus();
    };
    img.src = args.image;
  });
};
"""


def _click_points_colab(shown, titles, kind, half, done_text):
    """Collects mouse clicks in the output of a Colab cell, with a JavaScript
    widget."""
    from google.colab import output
    from IPython.display import display, Javascript

    height, width = shown.shape[:2]
    picture = np.clip(shown * 255.0 + 0.5, 0, 255).astype(np.uint8)
    longest = max(height, width)
    if longest > 2000:                       # downscale large images for display
        factor = 2000.0 / longest
        picture = cv2.resize(picture, (int(round(width * factor)), int(round(height * factor))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", picture[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("The image could not be prepared for display.")
    args = {
        "image": "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii"),
        "width": width, "height": height, "titles": list(titles), "kind": kind,
        "half": float(half), "doneText": done_text, "maxHeight": 850,
    }
    display(Javascript(_PICK_JS))
    points = output.eval_js("window.uwcPickPoints(%s)" % json.dumps(args))
    return np.array(points, dtype=float).reshape(-1, 2) - 1     # the widget returns 1-based pixel positions


def _click_points_window(shown, prompt, n):
    """Collects mouse clicks in a separate window (local run)."""
    previous = matplotlib.get_backend()
    plt.switch_backend(previous)     # load the current backend, so that it can be restored afterwards
    for backend in ("QtAgg", "TkAgg", "MacOSX"):
        try:
            plt.switch_backend(backend)
            break
        except Exception:
            continue
    else:
        raise RuntimeError(
            "A window for clicking could not be opened on this computer. "
            "Run the notebook on Google Colab, or give the click positions with the clicks input.")
    try:
        fig, ax = plt.subplots(figsize=(13, 8), dpi=80)
        ax.imshow(np.clip(shown, 0, 1))
        ax.axis("off")
        ax.set_title(prompt + "\nBackspace or right-click undoes the last click.", fontsize=16)
        points = plt.ginput(n, timeout=0)
        plt.close(fig)
    finally:
        plt.switch_backend(previous)
    if len(points) < n:
        raise RuntimeError("The window was closed before all the points were clicked. Run the step again.")
    return np.array(points, dtype=float)


def _click_points(shown, prompt, titles, kind, half, done_text):
    if "google.colab" in sys.modules:
        return _click_points_colab(shown, titles, kind, half, done_text)
    return _click_points_window(shown, prompt, len(titles))


def _order_corners(points):
    """Orders 4 points around their center, so that they form a simple polygon
    in whatever order they were clicked."""
    points = np.asarray(points, dtype=float).reshape(4, 2)
    center = points.mean(axis=0)
    return points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]


def clickChartMask(I, colors, brightness=1, patchSize=0.35, method="center", clicks=None):
    """Marks the patches of a color chart with mouse clicks.

    masks = clickChartMask(I, colors) asks for two sets of clicks on image I:
      Step 1: the 4 corners of the chart, starting at the corner next to the
              first patch (colors[0, 0]) and going clockwise. The chart is then
              shown straightened and zoomed in.
      Step 2: the center of every patch, in the order of the colors matrix:
              left to right along the first row, then the next row, and so on.
    Backspace or right-click undoes the last click.

    brightness (default 1) brightens the display only.
    patchSize  (default 0.35) is the side of each square mask, as a fraction
               of the distance between patch centers.
    method     (default 'center') chooses how a patch is marked in Step 2:
               'center'  - one click at the center of the patch. The mask is a
                           square of side patchSize around the click.
               'corners' - four clicks, one at each corner of the patch, in any
                           order. The mask is the whole area between them.
                           Pixels of I that are completely black (R = G = B = 0)
                           are left out of the mask. patchSize is not used.

    masks[name].mask is a True/False mask the size of I, and masks[name].pts
    are its corners in I (x, y in pixels, 0-based).

    Works with any color chart, for example:
        nRows = 4;  nCols = 6
        colors = np.array(['p%d' % k for k in range(1, nRows*nCols + 1)], dtype=object).reshape(nRows, nCols)

        I = readImage('anyImage.png') / 65535
        masks = clickChartMask(I, colors, 3, 0.25)
        masks = clickChartMask(I, colors, 3, method='corners')

    clicks (optional) gives the click positions in place of the mouse: a
    struct with the field corners (4 x 2) and, on the straightened chart,
    the field centers (one row for each patch) or, for the corners method,
    patchCorners (four rows for each patch).
    """
    I = np.asarray(I)
    assert I.ndim == 3 and I.shape[2] == 3, "I must be an RGB image."
    if method not in ("center", "corners"):
        raise ValueError("method must be 'center' or 'corners'.")
    byCorners = method == "corners"
    colors = np.asarray(colors, dtype=object)
    nRows, nCols = colors.shape
    nPatches = nRows * nCols
    names = [str(name) for name in colors.ravel()]
    H, W = I.shape[:2]
    shown = np.minimum(1, brightness * _as_float(I)).astype(np.float32)

    # Step 1: chart corners
    if clicks is not None:
        corners = clicks["corners"]
    else:
        corners = _click_points(
            shown, "Step 1: click the 4 corners of the chart (start next to %s, go clockwise)" % names[0],
            ["Step 1: click chart corner %d of 4 (start next to %s, go clockwise)" % (k, names[0])
             for k in range(1, 5)],
            "corners", 0.0, "Corners marked. The straightened chart is shown next.")
    corners = np.float32(corners).reshape(4, 2)

    # Straighten the chart
    def edgeLength(a, b):
        return np.linalg.norm(corners[a - 1] - corners[b - 1])
    outW = int(round(np.mean([edgeLength(1, 2), edgeLength(4, 3)])))
    outH = int(round(np.mean([edgeLength(1, 4), edgeLength(2, 3)])))
    tform = cv2.getPerspectiveTransform(
        corners, np.float32([[0, 0], [outW - 1, 0], [outW - 1, outH - 1], [0, outH - 1]]))

    # Step 2: patch centers, or the 4 corners of every patch
    half = patchSize * np.mean([outW / nCols, outH / nRows]) / 2
    square = half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    if byCorners:
        if clicks is not None:
            patchCorners = clicks["patchCorners"]
        else:
            patchCorners = _click_points(
                cv2.warpPerspective(shown, tform, (outW, outH)),
                "Step 2: click the 4 corners of each of the %d patches, patch by patch, row by row, starting at %s"
                % (nPatches, names[0]),
                ["Step 2: patch %d of %d: %s (row %d, column %d) - click corner %d of 4"
                 % (k, nPatches, names[k - 1], int(np.ceil(k / nCols)), (k - 1) % nCols + 1, corner)
                 for k in range(1, nPatches + 1) for corner in range(1, 5)],
                "patchCorners", 0.0, "Done: all the patches are marked")
        patchCorners = np.asarray(patchCorners, dtype=float).reshape(nPatches, 4, 2)
        flatPts = [_order_corners(patchCorners[k]) for k in range(nPatches)]
        notBlack = (I > 0).any(axis=2)
    elif clicks is not None:
        centers = clicks["centers"]
    else:
        centers = _click_points(
            cv2.warpPerspective(shown, tform, (outW, outH)),
            "Step 2: click the center of the %d patches, row by row, starting at %s" % (nPatches, names[0]),
            ["Step 2: click patch %d of %d: %s (row %d, column %d)"
             % (k, nPatches, names[k - 1], int(np.ceil(k / nCols)), (k - 1) % nCols + 1)
             for k in range(1, nPatches + 1)],
            "patches", half, "Done: all the patches are marked")
    if not byCorners:
        centers = np.asarray(centers, dtype=float).reshape(nPatches, 2)
        flatPts = [centers[k] + square for k in range(nPatches)]

    # Map the masks back to the original image
    inverse = np.linalg.inv(tform)
    masks = Struct()
    for k in range(nPatches):
        pts = cv2.perspectiveTransform(flatPts[k][None, :, :], inverse)[0]
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 1)
        mask = mask.astype(bool)
        if byCorners and (mask & notBlack).any():
            mask = mask & notBlack          # completely black pixels are left out
        masks[names[k]] = Struct(pts=pts, mask=mask)
    return masks


def makeChartMask(inImg, chart, colors, dim=None):
    """Marks the patches of a color chart with mouse clicks (see clickChartMask).
    The MATLAB function of the same name places draggable masks instead. chart
    and dim are accepted for compatibility and are not used."""
    return clickChartMask(inImg, colors)


# ---------------------------------------------------------------------------
# Values of the patches
# ---------------------------------------------------------------------------
def getPatchMean(I, mask):
    """Mean R, G and B of the pixels of I inside the mask."""
    I = np.asarray(I)
    mask = np.asarray(mask).astype(bool)
    assert I.shape[0] == mask.shape[0], "the mask is not the same size as the image"
    assert I.shape[1] == mask.shape[1], "the mask is not the same size as the image"
    if mask.sum() == 0:
        mask = ~mask
    return np.array([I[:, :, k][mask].astype(float).mean() for k in range(3)])


def getPatchValues(I, masks, locs, colors):
    """RGB values of chosen patches.

    I      : RGB image, rows x columns x 3
    masks  : a mask for each color patch (from clickChartMask)
    locs   : row and column of each patch of interest, as in MATLAB: the first
             row and the first column are 1 (e.g. [4, 1] is the white patch
             of a Macbeth ColorChecker)
    colors : the names of the patches of the chart

    Returns 3 x (number of patches): R, G, B of each patch.
    """
    locs = np.atleast_2d(np.asarray(locs, dtype=int))
    colors = np.asarray(colors, dtype=object)
    vals = np.zeros((3, locs.shape[0]))
    for i in range(locs.shape[0]):
        vals[:, i] = getPatchMean(I, masks[str(colors[locs[i, 0] - 1, locs[i, 1] - 1])].mask)
    return vals


def getChartRGBvalues(Irgb, masks, colors):
    """RGB values of all the patches of the chart, (number of patches) x 3,
    row by row of the colors matrix."""
    colors = np.asarray(colors, dtype=object)
    return np.array([getPatchMean(Irgb, masks[str(name)].mask) for name in colors.ravel()])


def getChartXYZvalues(chart, colors):
    """XYZ values of all the patches of the chart, (number of patches) x 3,
    row by row of the colors matrix. chart holds the properties of the color
    chart (from the chart's .mat file)."""
    colors = np.asarray(colors, dtype=object)
    return np.array([np.asarray(chart[str(name)].xyz, dtype=float).ravel() for name in colors.ravel()])


# ---------------------------------------------------------------------------
# Linearization and white balance
# ---------------------------------------------------------------------------
def getlincam(ref, RGB):
    """Values used to linearize camera RGB values.

    ref : luminance (Y) values of the neutral patches of the calibration target
    RGB : RGB values of the same patches, 3 x N

    Returns 3 x 4: a polynomial of degree 3 for each channel.

    Modified from the book "Computational Colour Science Using MATLAB",
    Westland & Ripamonti 2004.
    """
    RGB = np.asarray(RGB, dtype=float)
    ref = np.asarray(ref, dtype=float).ravel()
    return np.array([np.polyfit(RGB[k], ref, 3) for k in range(3)])


def linearizeRGB(p, inImg):
    """Linearizes an image with the values from getlincam. The result is
    limited to the range 0-1."""
    inImg = np.asarray(inImg, dtype=float)
    outImg = np.empty_like(inImg)
    for k in range(3):
        outImg[..., k] = np.polyval(p[k], inImg[..., k])
    return np.clip(outImg, 0.0, 1.0)


def whiteBalance(inImg, maskWS, maskDS, f=0.8):
    """White balances an image with a white and a dark standard.

    inImg  : RGB image, rows x columns x 3
    maskWS : mask of the white standard
    maskDS : mask of the dark standard
    f      : relative brightness of the white standard. f = 1 may saturate
             most images, so the default value is 0.8.
    """
    inImg = np.asarray(inImg)
    assert inImg.ndim == 3, "The image must be an RGB image."
    WS = getPatchMean(inImg, maskWS)
    DS = getPatchMean(inImg, maskDS)
    Iwb = f * (inImg.astype(float) - DS[None, None, :]) / (WS - DS)[None, None, :]
    return np.minimum(Iwb, 1.0)


def plotLinearization(RGB, ref, prs):
    """Plots the neutral patches before and after linearization.

    RGB : RGB values of the neutral patches, 3 x N
    ref : the reference luminance (Y) values from the color chart, N values
    prs : linearization values of each channel (from getlincam)
    """
    RGB = np.asarray(RGB, dtype=float)
    ref = np.asarray(ref, dtype=float).ravel()
    x = np.linspace(0, 1, ref.size)
    looks = [("r", "o", 15, "red channel"), ("g", "s", 10, "green channel"), ("b", "d", 15, "blue channel")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    for k, (color, marker, size, label) in enumerate(looks):
        ax1.plot(RGB[k], ref, color + marker, markerfacecolor="k", markeredgewidth=3, markersize=size, label=label)
        ax1.plot(x, np.polyval(prs[k], x), color + "-", linewidth=5)
    ax1.plot(x, x, "k:", linewidth=2)
    ax1.set_xlabel("Luminance values of neutral patches (Y)", fontsize=20)
    ax1.set_ylabel("camera intensity for neutral patches", fontsize=20)
    ax1.set_title("BEFORE LINEARIZATION", fontsize=20)

    for k, (color, marker, size, label) in enumerate(looks):
        ax2.plot(ref, np.polyval(prs[k], RGB[k]), color + "-" + marker, linewidth=5, markersize=10, label=label)
    ax2.plot(x, x, "k:", linewidth=2)
    ax2.set_xlabel("Luminance values of neutral patches (Y)", fontsize=20)
    ax2.set_ylabel("linearized camera intensity for neutral patches", fontsize=20)
    ax2.set_title("AFTER LINEARIZATION", fontsize=20)

    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=20)
        ax.legend(fontsize=20)
    fig.tight_layout()
