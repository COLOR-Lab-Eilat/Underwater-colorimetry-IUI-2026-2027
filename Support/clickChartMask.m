function masks = clickChartMask(I, colors, brightness, patchSize, method)
% clickChartMask: Marks the patches of a color chart with mouse clicks.
%
%   masks = clickChartMask(I, colors) asks for two sets of clicks on image I:
%     Step 1: the 4 corners of the chart, starting at the corner next to the
%             first patch (colors{1,1}) and going clockwise. The chart is then
%             shown straightened and zoomed in.
%     Step 2: the center of every patch, in the order of the colors matrix:
%             left to right along the first row, then the next row, and so on.
%             Each click paints its mask.
%   Backspace or right-click undoes the last click.
%
%   brightness (default 1) brightens the display only.
%   patchSize  (default 0.35) is the side of each square mask, as a fraction
%              of the distance between patch centers.
%   method     (default 'center') chooses how a patch is marked in Step 2:
%              'center'  - one click at the center of the patch. The mask is a
%                          square of side patchSize around the click.
%              'corners' - four clicks, one at each corner of the patch, in any
%                          order. The mask is the whole area between them.
%                          Pixels of I that are completely black (R = G = B = 0)
%                          are left out of the mask. patchSize is not used.
%
%   masks.(name).mask is a logical mask the size of I, and masks.(name).pts
%   are its corners in I.
%
%   Students can use this function for any custom color chart, for example:
%       nRows = 4;  nCols = 6;
%       colors = reshape(cellstr(compose("p%d", 1:nRows*nCols)), nCols, nRows)';
%       
%       I = im2double(imread('anyImage.png'));
%       masks = clickChartMask(I, colors, 3, 0.25);
%       masks = clickChartMask(I, colors, 3, [], 'corners');

if nargin < 3 || isempty(brightness), brightness = 1; end
if nargin < 4 || isempty(patchSize),  patchSize = 0.35; end
if nargin < 5 || isempty(method),     method = 'center'; end
byCorners = strcmp(validatestring(method, {'center', 'corners'}), 'corners');
assert(ndims(I) == 3 && size(I, 3) == 3, 'I must be an RGB image.')

[nRows, nCols] = size(colors);
nPatches = nRows * nCols;
names = reshape(colors', [], 1);
[H, W, ~] = size(I);
shown = min(1, brightness * im2single(I));

fig = figure('Name', 'Color chart', 'NumberTitle', 'off', 'WindowState', 'maximized');
ax = axes(fig, 'Position', [0.01 0.01 0.98 0.93]);   % image fills the window

% Step 1: chart corners
showImage(ax, shown);
corners = clickPoints(ax, 4, @(k) sprintf( ...
    'Step 1: click chart corner %d of 4 (start next to %s, go clockwise)', k, names{1}), ...
    @(x, y, k, ~) [plot(ax, x, y, 'y+', 'MarkerSize', 14, 'LineWidth', 2), ...
                   text(ax, x, y, sprintf('  %d', k), 'Color', 'y', 'FontSize', 14, 'FontWeight', 'bold')]);

% Straighten the chart
edgeLength = @(a, b) norm(corners(a, :) - corners(b, :));
outW = round(mean([edgeLength(1, 2), edgeLength(4, 3)]));
outH = round(mean([edgeLength(1, 4), edgeLength(2, 3)]));
tform = fitgeotform2d(corners, [1 1; outW 1; outW outH; 1 outH], 'projective');
flat = imwarp(shown, tform, 'OutputView', imref2d([outH outW]));

% Step 2: patch centers, or the 4 corners of every patch
half = patchSize * mean([outW / nCols, outH / nRows]) / 2;
square = half * [-1 -1; 1 -1; 1 1; -1 1];
showImage(ax, flat);
if byCorners
    patchCorners = clickPoints(ax, 4 * nPatches, @(k) sprintf( ...
        'Step 2: patch %d of %d: %s (row %d, column %d) - click corner %d of 4', ...
        ceil(k / 4), nPatches, names{ceil(k / 4)}, ceil(ceil(k / 4) / nCols), ...
        mod(ceil(k / 4) - 1, nCols) + 1, mod(k - 1, 4) + 1), ...
        @(~, ~, ~, pts) markPatchCorner(ax, pts));
    notBlack = any(I > 0, 3);
else
    centers = clickPoints(ax, nPatches, @(k) sprintf( ...
        'Step 2: click patch %d of %d: %s (row %d, column %d)', ...
        k, nPatches, names{k}, ceil(k / nCols), mod(k - 1, nCols) + 1), ...
        @(x, y, ~, ~) patch(ax, x + square(:, 1), y + square(:, 2), 'g', ...
                            'FaceAlpha', 0.4, 'EdgeColor', 'g', 'LineWidth', 1.5));
end

% Map the masks back to the original image
for k = 1:nPatches
    if byCorners
        flatPts = orderCorners(patchCorners(4*k-3:4*k, :));
    else
        flatPts = centers(k, :) + square;
    end
    [x, y] = transformPointsInverse(tform, flatPts(:, 1), flatPts(:, 2));
    mask = poly2mask(x, y, H, W);
    if byCorners && any(mask & notBlack, 'all')
        mask = mask & notBlack;     % completely black pixels are left out
    end
    masks.(names{k}).pts  = [x y];
    masks.(names{k}).mask = mask;
end
title(ax, 'Done: it is safe to close the figure window', 'FontSize', 16)
end


function showImage(ax, img)
% Shows img in ax, as large as the axes allow
cla(ax, 'reset');
imshow(img, 'Parent', ax, 'InitialMagnification', 'fit');
axis(ax, [0.5, size(img, 2) + 0.5, 0.5, size(img, 1) + 0.5]);
hold(ax, 'on');
end


function pts = clickPoints(ax, n, titleText, drawMark)
% Collects n clicks with ginput and draws a mark for each one.
% drawMark(x, y, k, pts) gets the newest click, its number and all the clicks so far
% Backspace or right-click undoes the last click
pts = zeros(0, 2);
marks = {};
while size(pts, 1) < n
    title(ax, titleText(size(pts, 1) + 1), 'FontSize', 16, 'Interpreter', 'none')
    [x, y, button] = ginput(1);
    if isempty(button), continue, end
    if button == 8 || button == 3
        if ~isempty(pts)
            delete(marks{end}); marks(end) = []; pts(end, :) = [];
        end
        continue
    end
    pts(end + 1, :) = [x y]; %#ok<AGROW>
    marks{end + 1} = drawMark(x, y, size(pts, 1), pts); %#ok<AGROW>
end
end


function marks = markPatchCorner(ax, pts)
% Marks the newest corner. The fourth corner of a patch also paints its mask
k = size(pts, 1);
marks = plot(ax, pts(k, 1), pts(k, 2), 'g+', 'MarkerSize', 10, 'LineWidth', 1.5);
if mod(k, 4) == 0
    quad = orderCorners(pts(k-3:k, :));
    marks = [marks, patch(ax, quad(:, 1), quad(:, 2), 'g', ...
                          'FaceAlpha', 0.4, 'EdgeColor', 'g', 'LineWidth', 1.5)];
end
end


function pts = orderCorners(pts)
% Orders 4 points around their center, so that they form a simple polygon
% in whatever order they were clicked
center = mean(pts, 1);
[~, order] = sort(atan2(pts(:, 2) - center(2), pts(:, 1) - center(1)));
pts = pts(order, :);
end
