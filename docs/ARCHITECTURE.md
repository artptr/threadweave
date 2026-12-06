# Architecture

## Goals

- Push visual quality as far as possible using only the CPU.
- Scale across all cores; keep the single-thread path fast too.
- Stay portable: standard C++20, no intrinsics or assembly. Vector units are reached through
  auto-vectorization of simple, well-shaped loops.
- Deterministic frames regardless of thread count, so the AI-assisted workflow can verify changes
  by hash and by looking at headless output.

## Frame pipeline (sort-middle, tiled, deferred)

```
 MeshInstance[] ─► 1 transform ─► S shadow setup + bin ─► S raster (depth only) ──┐  shadow maps
                   ∥ vertices     ∥ tri chunks             ∥ 64×64 map tiles       │
                               ─► 2 setup + bin ─► 3 raster (vis buffer) ─► 3b shade ─► Framebuffer.color
                                  ∥ tri chunks      ∥ 64×64 tiles             (same tile job)
                                                    with SSAO: 3 raster ║ AO ║ AO blur ║ 3b shade
                                                               (each ║ a separate parallel_for over tiles)
                                                    with 4x MSAA: 3 rasters 4 sample planes, 3b resolves (3d)
                                                    transparency: 3 then rasters fragment lists, 3b composites (3e)
                                                    light shafts: 3 raster ║ march ║ blur ║ 3b shade (3f)
                                                    full-precision colour: 3b writes Framebuffer.hdr, then
 4 post (bloom ║ … ║ compose: tonemap + sRGB) ─► Framebuffer.color                (4)
```

1. **Transform** (`Pipeline::transform`): `parallel_for` over vertices of each instance. Inputs and
   outputs are SoA float streams; the loop is plain multiply-adds with `TW_RESTRICT` and vectorizes.
   Produces clip-space position, world position and world normal, and, when sun shadows are on,
   light-space position (two coordinates across the shadow map, one along the light). Shadow
   proxies (`MeshInstance::shadow_mesh`) are transformed after all instances, only when some
   shadow map is rendered; the main view never draws them. Instances flagged
   `MeshInstance::sea_surface` keep each vertex's world x, z and take the height of
   `Lighting::sea` there (`sea_height`, see 5), in the same parallel pass; instances with a
   `MeshInstance::height_field` (`render/heightfield.*`) take the field's height and slope there:
   nested grids, finest first, sampled bilinearly with central-difference slopes one cell apart,
   blending into coarser grids as the vertex spacing at the vertex's distance (`height_spacing`)
   outgrows a grid's cells and near a grid's border, like mip levels. A fine mesh can so follow
   the camera over ground sampled once (`coast` flies its polar grids along the beach).

S. **Shadow pass** (`Pipeline::fit_shadow_cascades`, `layout_shadow_maps`, `shadow_setup_and_bin`,
   `shadow_raster`), when `Lighting::shadow` enables sun cascades or some `PointLight` has
   `casts_shadows`. All shadow maps of the frame (sun cascades, then six cube faces per shadowed
   point light) share one tile index space, so one setup pass and one raster pass cover them all.
   Instances with a `shadow_mesh` cast through that lower-detail proxy instead of their mesh;
   instances with `casts_shadow = false` cast nothing (torch sticks around their own flames).
   Cascaded shadow maps for the key light:
   - each cascade is an orthographic map fitted to the bounding sphere of one view-frustum slice
     (`ShadowSettings::splits`). The radius depends only on the projection, so the map scale never
     changes as the camera turns, and the centre is snapped to whole texels so the texel grid stays
     fixed in the world. Shadow edges don't crawl while the camera moves;
   - setup runs over triangle chunks like stage 2, but emits lean `DepthSetup`s (edges, bbox, depth
     plane; `TriSetup` extends it with attributes) via `clip_and_setup_depth`, per cascade the
     triangle overlaps. Only faces turned **away** from the light are kept (vertex order is
     swapped so ordinary back-face culling does it; facing is decided once per triangle since it
     is the same in every orthographic cascade). Lit surfaces therefore never shadow themselves,
     which removes most acne without large biases. Casters should be closed meshes;
   - depth is clamped at the cascade's near end ("pancaking"), so casters between the light and the
     cascade, such as mountains, still occlude;
   **Cached static shadows** (`ShadowSettings::cache_static`, `render/shadow_cache.*`): casters
   that never move are passed apart (`Pipeline::render`'s `static_casters`, `Scene::static_casters`)
   and their sun-cascade depth is kept between frames:
   - each cascade gets a texel grid fixed in light space (texel size from the view slice's sphere
     with a tile of margin) cut into 64×64 tiles; its window moves in whole tiles, and its depth
     range spans the static casters (plus `caster_reach`) instead of following the view;
   - the cache holds the window plus a one-tile ring, (T + 2)² slots addressed by global tile
     modulo T + 2. Missing window tiles are rendered at once; ring tiles ahead of the window
     `cache_prefetch` per frame. A tile is rendered from the static casters whose light-space
     bounds overlap it (vertices transformed on demand, the usual ortho setup and depth raster),
     in coordinates relative to a whole-tile origin with a power-of-two scale, which is exact: a
     tile's depth is a pure function of its global tile and the casters, so a frame never depends
     on the frames before it (tested by walking against rendering fresh);
   - each frame's shadow raster starts a sun tile from its cached copy instead of 0 and adds the
     frame's own (dynamic) casters, max depth as usual. A static caster may give
     `shadow_mesh_far`, cast in cascades from `far_from` on;
   - the cache covers the sun only. A static instance that is also drawn among the frame's
     instances either casts nothing there (`casts_shadow = false`) or, where point lights cast
     shadows, sets `MeshInstance::sun_cached`: it still casts into the cube maps, and into the
     cascades too whenever the cache is off;
   - the lookups are unchanged: they select cascades by containment.
   Cube maps for point lights (`ShadowSettings::point_resolution` per face):
   - six reverse-Z perspective faces around the light (`kCubeFaces`), each a little wider than
     90° (NDC scaled by `ShadowFrame::point_scale`) so the filter has border texels at cube edges;
   - per triangle and light: radius test against the triangle's bbox, facing decided once in
     world space (again only faces turned away from the light are kept), then the faces whose
     frustum the triangle touches. A triangle well inside one face skips the other five. The
     light's own visible body (`PointLight::self_instance`) is left out of its map;
   - raster: `parallel_for` over the tiles of all maps, depth only (`raster_depth_in_tile`,
     the same 64-trip block kernel without the id store). Max-depth is order independent, so the
     maps are deterministic regardless of scheduling.
   **Coloured shadows** (`ShadowSettings::transmit`, sun cascades only): transparent instances
   without a proxy (and not additive) become *transmitting* casters instead of casting nothing.
   - setup: per cascade the triangle overlaps, one layer per surface the light crosses: faces
     turned towards the light (vertex order kept), or both sides of a two-sided pane. The setup is
     kept with its world normal and material (`TransmitSetup`) and binned over the cascade's tiles
     in bins of its own. Cascade tiles with any such bin get a *slot* of four planes (64 KiB): the
     depth of the transparent caster nearest the light, and the product of all their
     transmittances in r, g, b.
   - raster, in the same tile job as the depth: `raster_cover_in_tile` (the 64-trip kernel with no
     depth test, writing coverage and depth) marks the texels a triangle covers; each one is
     moved back into the world from its map position and depth, and
     `shadow_transmittance(material, position, normal, light)` multiplies into the slot: what
     `shade_glass` would transmit seen from the light (fresnel at the light's angle, the stained
     pane's tint, nothing through the lead, haze dimming by half of its scattering), or `1 − opacity`
     shaped as the material's fragment coverage. Bins are walked in chunk order, so the products
     round identically for any thread count; the depth is a max, order independent anyway.
   - lookup (`sun_visibility_tinted`, opaque receivers only: a pane must not filter itself): with
     the PCF's own offset position, a bilinear 2×2 over the slot texels; a texel tints the key light
     only where the receiver lies more than two texels farther from the light than its caster.
     Lit points only, and a footprint inside a tile without a slot returns 1 at once. Scenes
     without transparent casters never allocate a slot and shade exactly as before.

2. **Setup + bin** (`Pipeline::setup_and_bin`, `clip_and_setup`): `parallel_for` over triangle chunks
   (chunk size depends only on triangle and thread counts; several chunks per thread). Per triangle:
   - trivial frustum reject;
   - clip against the near plane and a ±8k-pixel **guard band** only when needed (Sutherland–Hodgman,
     fan re-triangulation), so screen-edge triangles skip clipping and coordinates stay bounded;
   - snap to 1/16 pixel, back-face cull, compute integer **edge functions** (`int64`, exact) with the
     top-left rule folded into the constant term, and float **plane equations** for depth, 1/w and
     attribute/w;
   - append the setup to the chunk's own array and its index to the chunk's per-tile bins
     (multi-tile triangles are tested per tile). No atomics, no sharing between chunks;
   - for a textured material, also a `CardSetup` at the same local index in a parallel per-chunk
     array (see 3g); untextured setups carry nothing extra.

3. **Raster + shade** (`Pipeline::raster_and_shade`): `parallel_for` over 64×64 tiles, one job owns a
   tile. The tile's depth and visibility planes (32 KiB) stay in L1/L2.
   - Clear tile, then walk bins **in chunk order** — this is submission order, which makes the result
     independent of thread count.
   - `raster_triangle_in_tile` walks 8×8 blocks: reject blocks outside any edge, take a test-free fast
     path for blocks fully inside, otherwise test per pixel. Triangles whose bbox within the tile
     is at most 3×3 pixels skip the blocks and test those pixels directly with the same exact edge
     functions and depth expression (output is identical). Each block is 64 consecutive elements
     (block-linear layout), so the kernel is one flat 64-trip loop in 32-bit lanes with branch-free
     selects, which auto-vectorizes at full width. Depth test is reverse-Z GREATER. The kernel
     runs over only the block rows inside the triangle's bounding box.
   - With `Lighting::depth_bounds` (castle) the tile job also keeps, per sample, a lower bound on
     the depth stored in each block (0 when cleared; recomputed after each kernel run as a
     vectorized integer min over the block's depth bits) and skips a block when the triangle's
     depth plane over the rows it covers, evaluated at their corners with a small margin, is not
     nearer than that bound: no sample there could pass. Its own entry point
     (`raster_triangle_samples_in_tile_bounded`) and template instantiation, so scenes without it
     run the plain path unchanged; it pays only where large triangles hide each other.
   - Visibility buffer: raster writes only depth + a triangle id (`chunk << 22 | local`). Overdraw
     therefore costs a depth compare and two stores, never shading.
   - `shade_tile` resolves each visible pixel once: perspective-correct attributes from the plane
     equations, then the triangle's `MaterialDesc` (from the scene's material table,
     `Lighting::materials`) picks a `ShadingModel`: metal, checker, terrain, animated water with sky
     reflection, tiled stone, foliage, matte, crystal, emissive, mossy masonry, jungle ground,
     bump-mapped masonry, polished metal, wood, flame, glass, bark, meadow, grass, textured (3g).
     Lighting is key + fill Blinn-Phong, hemispheric ambient (`Lighting::ambient_scale`) and up to
     16 windowed point lights; fog is exponential or analytic height fog with sun in-scattering,
     ACES tonemap, 4096-entry sRGB LUT. With `Lighting::fog_sky` the sky is fogged too, by the fog
     a ray crosses on its way out (in closed form for height fog), so dense fog has no darker sky
     showing behind the fogged distance. Background pixels shade a procedural sky, optionally with
     drifting cumulus (`Lighting::cloud_cover`, also seen in water reflections), or a night sky
     (`Lighting::stars`): stars on a grid over the faces of a cube around the viewer (one
     candidate per cell, away from the cell border so none is clipped), a faint Milky Way, and a
     moon disc with maria and a halo in the key light's direction.
   - **Tiled light culling** (`tile_lights`): before shading a tile, every point light's sphere is
     tested against the tile's sub-frustum (four side planes through the camera, widened by one
     pixel for MSAA samples) and the view-depth range of the tile's samples (an integer min/max
     over the depth planes; positive floats order like their bits, and that reduction vectorizes).
     The per-pixel loops (`point_lights`, the polished-metal loop, `point_scatter`) then walk only
     the tile's bit mask, in index order. The tests are conservative with margins, so a culled
     light is one every pixel would have skipped: the image is bit-identical to looping over all
     lights (checked on sanctuary and castle hashes).
   - Procedural surface detail comes from integer-hashed value noise evaluated per shaded point
     (no textures): masonry courses and per-block tone/tilt, moss, lichen and rain streaks
     (`kMossyStone`); soil, grass, cliffs and a far forest roof (`kJungleGround`); leaf-colour
     blotches, clump shading, a jittered shading normal and backlit translucency (`kFoliage` with
     its params set; with `param[3]` thin two-sided blades also transmit the key light falling on
     their far side, and look up its shadow on that side, like glass); bark plates and furrows
     that bump the shading normal by finite differences of ridged noise stretched along y, with
     moss and lichen (`kBark`); meadow grass in lush and dry patches with wildflowers and leaf
     litter under a tree (`kMeadow`); grass blades that take the meadow's colour at their own
     position, so they match the ground they grow from, shade with the sky-side normal of the
     two-sided blade, glow when looking towards the sun and turn into the ground's own shading with
     distance, so the field has no seam where the scene stops drawing blades (`kGrass`). Patterns
     fade out with distance before they would alias, since MSAA does not filter inside a triangle.
     These materials and the cloudy sky live in `TW_NOINLINE` functions so they do not bloat
     `shade_point` for the others.
   - **Bump mapping without textures** (`kMasonry`): the shading normal is tilted by the analytic
     gradient of a procedural height field in the face's plane (projected along the dominant
     normal axis; top faces get a paving grid): rows of random block length and offset, a
     bevelled border whose edge distance is perturbed by gradient noise (chipped arrises), a
     slight dome and tilt per block, and two octaves of value noise with analytic derivatives
     (`value_noise2_grad`). The bumped normal drives the key and point lights, so grazing torch
     light picks out every joint; the geometric face still decides whether the key light reaches
     it. The relief fades out between 14 and 45 world units of distance.
   - `kPolished` mirrors a procedural surround (a bright horizon band broken into patches by noise
     over the reflection direction, a dim floor, a dark roof) with Schlick fresnel, plus a ^256
     mirror image and a ^32 glare lobe of the key and every point light (its own shadowed light
     loop). `kWood` streaks grain along a world axis and can cut planks; `kFlame` is unlit, with
     upward-scrolling turbulence and a hot core facing the eye.
   - **Halos** (`point_scatter`, `Lighting::point_scatter`): light scattered towards the eye by the
     air around each point light, integrated along the view ray from the camera to the visible
     surface (or far away for the sky) in closed form: inside the light's scattering sphere the
     integral of 1/d² is an arctangent difference, computed as one `fast_atan2` (minimax polynomial),
     faded to zero at the sphere's edge. A halo counts only where the ray's closest point to the
     light is lit in that light's cube map (one lookup), so torches behind walls do not glow
     through them, and it fades out as the camera enters the halo (otherwise the whole view would
     wash out like fog).
   - Shadows (`sun_visibility`) scale the key light's diffuse and specular terms. Pick the finest
     cascade that contains the point (with room for the filter), offset the receiver along its
     normal (`normal_offset` texels) and push it a little *away* from the light (`depth_bias`: the
     maps hold back faces, so a bias towards the light would leak light along every contact where a
     caster stands on a receiver), then run a 4×4-texel PCF (three
     bilinear taps per axis, fixed shape). Near a cascade's border it cross-fades into the next
     one; the last fades out to unshadowed. Skipped for pixels the key light can't reach anyway,
     which therefore get no key highlight either (the Blinn lobe can be nonzero for n·l ≤ 0).
   - Ambient occlusion (`ssao_at`, when `Lighting::ao.radius > 0`) scales the hemispheric
     ambient and the fill light; water and emissive materials ignore it. See 3c.
   - Point-light shadows (`point_visibility`) scale that light's diffuse and specular where it
     reaches the surface (n·l > 0): offset and bias grow with distance from the light (texel size
     does), then one bilinear 2×2 lookup on the cube face the point falls on. A point light behind
     the surface (n·l ≤ 0) adds no highlight either: the Blinn lobe can still be nonzero there,
     and without a shadow lookup it would light silhouettes facing away from the light.

3c. **Screen-space ambient occlusion** (`render/ssao.*`, `Lighting::ao`). AO reads depth across
   tile borders, so with AO on, stage 3 runs as four `parallel_for`s over tiles instead of one:
   raster every tile, raw AO, blur, shade. Each pass writes only its own tile's texels and reads
   planes the previous pass completed, so the output stays independent of the thread count. With
   AO off the fused raster+shade job runs as before.
   - **Raw AO** (`ssao_tile`) at half resolution: texel (hx, hy) belongs to pixel (2hx, 2hy). View
     depth comes from the depth plane (`near / depth`, reverse-Z), the normal from the visibility
     buffer (the triangle's interpolated normal, which is smooth across facets and exact at
     silhouettes, unlike a normal rebuilt from depth). 12 depth samples on a spiral disc of world radius
     `radius`, capped at `max_screen_radius` of the frame height. Each sample occludes by
     `max(0, cos(angle above the tangent plane) − bias) · max(0, 1 − d²/r²)`, and AO is
     `1 − intensity · mean`. Below a 2-pixel disc (distant terrain) AO fades to 1 and is skipped.
     The loop runs in three fixed-trip stages (sample pixels, gathers, occlusion terms); the first and
     last vectorize.
   - Rotation and radial offset of the spiral cycle over a 4×4 texel pattern (Bayer order). The
     **blur** (`ssao_blur_tile`) is a 5×5 depth-aware box whose end taps have half weight, which
     spans exactly one period of that pattern per axis: every texel averages all 16 rotations
     (192 directions) and the pattern disappears without noise or temporal accumulation.
   - **Upsample** (`ssao_at`, in shading): bilinear over the pixel's half-resolution neighbours,
     each tap weighted down as its view depth departs from the pixel's (6% tolerance), so AO does not
     bleed across silhouettes. Where AO is exactly 1 (open ground, nothing within the radius) the
     shaded colour is bit-identical to AO off.

3d. **Multisample anti-aliasing** (`Framebuffer` constructed with 4 samples; the app and `tw_bench`
   default, `--msaa 1` turns it off and is bit-identical to the single-sample renderer).
   - **Samples**: 4x rotated grid at (−2,−6), (6,−2), (−6,2), (2,6) sixteenths of a pixel from the
     centre (`kSampleOffsets4`): one sample per row and column of the 4×4 sub-grid, so near-horizontal
     and near-vertical edges get four coverage levels. The offsets lie on the snapping grid and the
     edge coefficients `a`, `b` are multiples of 16, so a sample's edge function is the pixel-centre
     one plus an exact integer: each sample keeps the exact top-left rule, and meshes stay
     watertight per sample.
   - **Setup/bin**: the pixel bbox is widened by the largest offset (`Viewport::sample_margin`), and
     tiles are tested with the same margin (`triangle_may_cover`), so slivers that cover only
     off-centre samples survive.
   - **Raster** (`raster_triangle_samples_in_tile`): per triangle and 8×8 block the edge values are
     computed once; each sample then gets its own reject/accept test and runs the same 64-trip
     kernel into its own plane, with depth evaluated at the shifted point. Sample 0 is the
     framebuffer's regular depth/visibility plane, so SSAO, `depth_at` and `visibility_at` read it as
     before; samples 1–3 live in extra planes of the same tiled layout
     (`Framebuffer::tile_sample_depth` / `tile_sample_visibility`). A tile's working set grows to
     128 KiB (L2).
   - **Resolve** (`shade_tile`, `resolve_edge_pixel`): a pixel whose four sample ids agree (most
     pixels) is shaded once at its centre, exactly as without MSAA. Otherwise samples are grouped
     by triangle (sky is a group too), each group is shaded once at the centroid of its samples
     (inside its triangle, so attributes never extrapolate past an edge), and the tonemapped
     colours are averaged by coverage before sRGB quantization. Resolving after the tonemap keeps
     a bright edge on a dark background at its visible coverage instead of letting the HDR value
     dominate the pixel.
   - Edges between triangles of one mesh resolve too. That costs extra shading (≈1.2 evaluations
     per pixel on sanctuary), but it supersamples shading exactly where it changes fastest (the rim
     light along silhouettes, snow lines on ridges), and colour edges that follow triangle edges
     (the checker floor) come out smooth. A merge of same-surface pixels was measured and
     rejected (see PERFORMANCE.md). Shading aliasing *inside* a triangle (procedural patterns,
     specular sparkle) is not addressed: MSAA shades once per triangle per pixel.

3e. **Transparency** (`MaterialDesc::blend`: `kAlpha`, `kAdditive`; `ShadingModel::kGlass`).
   An order-independent k-buffer per pixel, built inside the tile job, so it needs no sorting of
   triangles and no locks.
   - **Setup/bin**: instances whose material is transparent are known per instance; their
     triangles go into a second set of per-(chunk, tile) bins (`transparent_bins_`). Two-sided
     materials (`MaterialDesc::two_sided`) skip back-face culling and shade with the normal facing
     the eye. Only tiles with transparent bins get a *slot* of fragment lists, so the memory and the
     clearing scale with the transparent part of the screen (148 KiB per slot).
   - **Raster** (`raster_fragments_in_tile`): after all opaque triangles of the tile. Per 8×8 block
     and sample, the same edge and depth expressions as the opaque kernel produce a coverage mask
     (`cover_block`, a 64-trip branch-free loop): sample s is set where the triangle covers it and
     is nearer than the finished opaque depth of that sample. Pixels with a non-zero mask insert
     (depth at the pixel centre, triangle id, mask) into a list that keeps the `kMaxFragments` = 4
     nearest, sorted by (depth descending, id ascending). The k largest elements of a set under a
     total order do not depend on insertion order, so the lists, and the image, do not depend on
     submission order or threads. Beyond four layers the farthest, most occluded ones are dropped.
     Transparent triangles never write depth or visibility, so SSAO and light culling see only
     the opaque surfaces.
   - **Shade** (`resolve_transparent_pixel`): a pixel with fragments shades its opaque samples
     once per distinct triangle (as an edge pixel would) and every fragment once at the centroid of
     the samples it covers. With `merge_edges` materials, an opaque group that continues an
     earlier group's surface takes its colour, and so does a fragment that continues an earlier
     fragment's surface over other samples (adjacent triangles of one water sheet are one layer);
     pixels without such materials shade exactly as before. A fragment returns emitted light E and a per-channel transmittance T
     (`(1 − opacity)` for `kAlpha`, 1 for `kAdditive`, `(1 − fresnel) · tint · (1 − haze)` for
     glass). Each sample is composited back to front in linear HDR, `c = E' + T · c`, tonemapped and
     averaged with the others; samples that see the same surface through the same fragments
     composite once. Pixels without fragments take the unchanged opaque path, so scenes without
     transparency render bit-identically to before.
   - **Fog and halos stay exact**: the opaque colour already holds the fog and halo light along the
     whole ray. A fragment at fog transmittance `fog` with halo light S in front of it contributes
     `E' = fog · E + (1 − T) · ((1 − fog) · fog_colour + S)`: the fog and halo in front of it are
     added only in proportion to what it hides. With T = 1 (additive) only `fog · E` is added.
   - **Light culling**: tiles with fragment lists drop the near bound of their depth range
     (fragments lie anywhere in front of the opaque surfaces), so point lights still reach glass
     near the camera; the far bound holds since every fragment is in front of an opaque sample.
   - **Shadows**: transparent instances cast none (moonlight still falls through the castle's
     windows) unless the instance has a `shadow_mesh`, which then casts opaque, or the scene turns
     on coloured sun shadows (`ShadowSettings::transmit`, stage S), where they filter the key
     light. Point-light shadows ignore them. Transparent surfaces receive sun and point-light
     shadows; glass looks up the light's side of the surface, since it is lit through from either
     side.
   - `kGlass`: Schlick fresnel reflection of the sky (or uniform surroundings), ^128 highlights
     of the key and point lights, *haze* that scatters light arriving from either side (old glass
     glows when lit from behind), and optional leaded stained glass: diamond quarries in the plane
     of the dominant normal axis, each pane's tint drawn towards a jewel palette, with lead cames
     whose edges widen to one pixel's footprint with distance before they would alias.
     Additive `kFlame` fades towards its silhouette, so flames have soft edges. Blended
     `kEmissive` bodies are thinner at the rim (opacity × (0.3 + 0.7 n·v)); blended `kCrystal`
     turns opaque towards grazing angles (opacity + (1 − opacity)(1 − n·v)²) and tints what it
     transmits by its base colour (normalized to its brightest channel), like a coloured gem.
     Sanctuary's crystals are two-sided, so their far facets show through, and keep casting
     solid shadows through their own mesh as `shadow_mesh`.

3f. **Light shafts** (`render/shafts.*`, `Lighting::shafts`, needs sun cascades): the key light
   scattered towards the eye by the air, with the air in shadow left dark, so moonlight shows as
   beams through doorways and windows and the battlements cast shadows into the mist. Laid out like
   SSAO: with shafts on, stage 3 splits into raster, march, blur and shade passes over tiles.
   - **March** (`shafts_tile`) at half resolution, texel (hx, hy) for pixel (2hx, 2hy): `steps`
     points along the view ray from the camera to the visible surface (sky: `max_distance`, where
     every ray is capped). Each point is looked up
     in the finest cascade containing it, one texel, lit or not, times the coloured transmittance
     of any transparent caster in front of it (`transmit_texel`); beyond the cascades it is lit.
     The sum is weighted by the fog's extinction to the point (one `exp` per ray, then a factor
     per step) and the Henyey–Greenstein phase of the angle to the light (`anisotropy`, normalized
     to 1 for g = 0), times `density` and the step length. A point outside the optional world box
     `volume_min`..`volume_max` scatters only `outside` times as much: castle fills its hall with
     smoky air (`density` 0.1) and leaves the night outside nearly clear (`outside` 0.03), since
     uniform haze over the open courtyard looked like fog, not moonlight. The box must stay inside
     the room: castle's ends at the wall tops, as above them it would hold the open air over the
     roof slopes and show as haze on the roof.
   - The steps' offset along the ray cycles over a 4×4 Bayer pattern of texels; the **blur**
     (`shafts_blur_tile`) is SSAO's 5×5 box with half-weight end taps, so each texel averages all
     16 offsets (16 × `steps` points per ray) without noise. Depth-aware with a loose tolerance
     (25% of view depth): the scattered light varies slowly with distance, and a tight tolerance
     would leave the pattern on floors seen at a grazing angle.
   - **Upsample** (`shafts_at`) at the depth of sample 0, added to the linear colour before the
     tonemap: interior pixels, every group of an edge pixel and every composited sample of a
     transparent pixel. Over transparent fragments the shafts are added after compositing,
     undimmed by the glass (they are only known up to the opaque surface). The tile loop has an
     instantiation with and one without shafts, so scenes without them shade exactly as before.

3g. **Textures, cutout cards and baked impostors** (`render/texture.*`, `MaterialDesc::texture`,
   `MaterialDesc::cutout`, `Lighting::textures`, `Pipeline::capture`, `demo/impostor_bake.*`).
   Everything else is procedural; textures exist so that geometry too dense to draw (a fir's
   needles) can be drawn once, baked by the engine itself, and shown on cards.
   - **Texture**: a mip chain of 8-bit planes: sRGB colour (decoded through a table), linear alpha
     and optional normals in the surface's tangent frame (x along u, y along v, z out of the front
     face). Built at construction from float planes: colour under fully transparent texels dilated
     from their neighbours, mips averaged weighted by alpha, and alpha mips scaled so the fraction of
     texels passing the cutoff matches level 0 (coverage-preserving; otherwise cut-out foliage thins
     with distance). Sampling is trilinear with clamped addressing, pure float math.
   - **Coordinates without new attributes**: textured meshes must be flat per triangle (cards).
     Their (u, v) is then an affine function of world position on each triangle; setup computes
     it once per source triangle (gradients in the triangle's plane) and turns it into screen planes
     of u/w and v/w as linear combinations of the setup's position/w and 1/w planes, stored in the
     side array (`CardSetup`, with the world directions of growing u and v: the tangent frame).
     Clipping keeps positions on the triangle, so the pieces share the map. `TriSetup` keeps its six
     attributes and untextured scenes are untouched.
   - **Shading**: u, v from the planes, the mip level from their exact screen derivatives (that
     of the footprint's short axis, up to 4:1 anisotropy, so cards seen edge-on stay sharp); the
     texel's normal replaces the shading normal (the shadow lookup keeps the geometric one, so no
     acne), its colour tints the albedo (`kTextured`, or `kFoliage`'s own colours). A normal that
     filtering cancels (needles facing both ways) falls back to the face normal.
   - **Cutout raster** (`raster_cutout_samples_in_tile`): a sample is covered only where the
     pixel's texel passes the alpha test. Per 8×8 block, once for all samples: the mip level from the
     derivatives at the block centre, coordinates exact at the four corner pixels and bilinear
     between them (no divide per pixel; over 8 pixels the perspective error is far below a texel),
     the nearest texel's alpha per pixel (vectorized index math, scalar gather), or a bilinear
     blend of four where level 0 is magnified (texel edges would step). Each sample then
     compares it against its own threshold spread around the cutoff (cheap alpha-to-coverage),
     so silhouettes and partly covered texels antialias like triangle edges; an opaque texel
     passes every sample, so a fully opaque cutout texture rasterizes bit-identically to the plain
     kernel (tested with and without depth bounds). The bin walk dispatches per triangle only
     when some instance has a cutout material. Shadow maps do not apply the test: cutout
     instances should cast through a `shadow_mesh`.
   - **Capture** (`Pipeline::capture`): the frame pipeline without shadows, AO, shafts, point
     lights or fog; the shading pass runs `shade_point`'s capture instantiation, which stops after
     the material and returns its albedo and shading normal, per sample, into float planes with the
     pixel's coverage.
   - **Baking** (`demo::bake_atlas`): one capture per view, camera 400 frame-heights away with a
     narrow field (all but orthographic), 2× supersampled and 4x MSAA, downsampled by coverage into
     a texture atlas; normals are stored in each picture's tangent frame (right, down, towards the
     eye). Deterministic for any thread count like any frame.

4. **Full-precision colour and bloom** (`Framebuffer::enable_hdr`, `Lighting::bloom`,
   `render/bloom.*`, `compose_rows`). Off by default; a frame with bloom turns the planes on.
   - **Colour planes**: three float planes (r, g, b), linear rows like the colour plane, holding
     scene colour times exposure: what the tonemap takes. The shading tile loop has an
     instantiation that stores there instead of tonemapping and quantizing. Interior pixels store
     their linear colour. Pixels that resolve several surfaces (MSAA edges, transparent fragments)
     keep resolving after the tonemap, as without the planes, and store the exact inverse of the
     tonemap of the result: the Narkowicz ACES fit is a ratio of quadratics, so that is the root of
     a quadratic (`inverse_tonemap`; tonemap reaches white at ~7.24). Antialiasing therefore looks
     the same, and without bloom the composed image is within one sRGB step of the direct one
     (exact on single-surface pixels).
   - **Bloom** (`BloomChain::run`), each pass a `parallel_for` over the rows of the level it writes,
     reading only planes earlier passes completed:
     prefilter to half resolution (per pixel a soft-knee bright pass, `threshold` ± `knee`; per 2×2
     block an average weighted by 1 / (1 + bright luminance), Karis's weighting, so a sub-pixel
     glint cannot flicker the bloom); then each further level a 2×2 box of the one before
     (`levels`, default 6, down to 1/64 resolution); every level blurred by a separable 5-tap
     binomial; then from the smallest level up, each level += a bilinear upsample of the next.
     Level 0 then holds every level's blur summed, each spreading twice as far as the one before.
     The upsample is split into a vertical lerp of the source row and a fixed 0.25 / 0.75
     expansion of pairs (`lerp_rows`, `expand_pairs`), so every loop of the chain vectorizes.
   - **Compose** (`compose_rows`, bands of rows): the bloom sum, upsampled the same way and scaled
     by `intensity / levels`, is added to the linear colour, which is tonemapped into a float
     row (vectorized) and looked up in the sRGB table. Moving the tonemap out of the shading loop
     into this vectorized pass saves more than the pass costs on castle and sanctuary.

   - **Colour grade** (`Lighting::grade`, `ColorGrade`): after the tonemap, saturation about the
     luminance and a tint per pixel (a vectorized pass over the tonemapped rows), and contrast as
     an S-curve on sRGB values built into the sRGB table (`graded_srgb_lut`, rebuilt only when the
     contrast changes), free per pixel. A frame with a grade that is not neutral turns the
     full-precision planes on, like bloom; a neutral grade takes the old path.

5. **Sea** (`render/sea.*`, `Lighting::sea`, `ShadingModel::kSea`, `kCoast`; scene `coast`).
   A sea is a height field over x, z that animates with time, evaluated analytically wherever it
   is needed: per vertex by the transform (geometry), per pixel by the water's shading (normals,
   foam) and by every opaque point under it (depth, caustics). All of it is pure float math of
   (x, z, t): deterministic, no textures, no state between frames.
   - **Waves.** Wind chop (up to 8 sines) displaces the geometry and fades in water shallower than
     `chop_depth`; ripples (up to 16, too small for the mesh) only shape normals and caustics, their
     wavefronts bent by a shared noise field (`SeaWave::warp`) so they never add up to a lattice.
     Waves shorter than ~3 footprints fade out and their slope variance is kept: the vertex pass
     uses the mesh spacing at the vertex's distance, shading the pixel's footprint (stretched at
     grazing angles). Both wave sets live in padded SoA lanes (`SeaWaveLanes`), so each per-wave
     loop is fixed-trip and vectorizes (`fast_sincos`: quadrant reduction and polynomials,
     branch-free), and the lanes are summed in a fixed halving order (`lane_sum`).
   - **Shore field** (`SurfField`, built by the scene): grids, optionally turned to follow the
     coast, nested finest first, holding per node the ground height, the phase of the surf's wave
     train and its wave vector (the scene integrates the shallow-water wavenumber across the shore
     and keeps the along-shore one, Snell's law, so crests turn towards the beach), and the phase
     the train has where it reaches the shoreline. The coast sends its swell in square to the
     shore: at any deep-water angle a crest reaches the sand at one end first and its break races
     along the beach at `omega / k_along` (48 m/s at 15 degrees), crawling along past a moving eye. Off every field the sea is `open_depth` deep.
   - **Surf.** Each wave of the train has its own height (hashed from its cycle number) and a
     slowly varying along-shore factor, which scales the height only: breaking (where, when, the
     crest's steepening, the lip) follows the unscaled height, so a crest breaks along the whole
     beach at once instead of first where the surf is largest and then running off along the shore
     from there both ways. Heights shoal by Green's law and saturate at
     `breaker_index` times the depth (a smooth min); the profile is two raised-cosine halves,
     squared, whose crest moves from mid-cycle towards the front as the wave nears breaking (a
     steep face). The mean wave's mean is subtracted, so all waves share a trough and the surface
     stays continuous from wave to wave. Whitewater covers the upper face of breaking waves and
     lingers behind their crests, clearing with `foam_decay`; the foam pattern rides the orbital
     motion. Breaking is the only place foam is made: the swash carries it, it is never made
     again on the beach. A second, smaller train (`swell2_height`, faster by `swell2_ratio`; its
     phase is the main one's times that, nearly exact in shallow water) shoals into ridges that
     roll in between the breakers and fade at the waterline. The scene integrates the phase with
     the bore celerity √(g (h + H)), so a broken wave does not stall in the last centimetres of
     depth and reaches the shore when its swash starts.
   - **Plunging breakers** (`sea_breaker_lips`): the height field cannot overturn, so the lip is
     a mesh of its own, rebuilt each frame by the scene (`update`) from rays across the surf
     zone. On each ray the crests are found where the phase passes a crest (the cycle minus the
     crest's place in it crosses an integer); the one breaking hardest gets a profile: thrown
     forward off the crest past the wave's face, then curling over a radius of half the wave's
     height until it lands, hooked, at the trough in front of the face (a barrel). It grows as the
     breaking ratio passes 1, then shortens to nothing and whitens as the wave collapses into a
     bore; rays without one shrink to a point, so lips taper and peel along oblique crests.
     Normals come from the grid of profiles; their length above 1 carries the whitewater cover,
     which `kSea`'s lip shading (`param[0]`) reads: two-sided, a sheet of water `param[1]` thick
     that mirrors the sky, transmits tinted light and glows turquoise with the sunlight scattered
     inside it, strongest against the sun.
   - **Turbulence.** Where waves have broken (surf zone, swash), `SeaSurface::turbulence`: the
     surface boils (a drifting noise gradient on the normal), foam is looked up through `swirl`,
     a point traced back through a divergence-free flow (the curl of two drifting noise layers)
     by `eddies` metres per second of the foam's age after it has settled (never the fresh
     whitewater on a face or the swash's leading line), so it winds into lazy eddies; and the
     water carries stirred-up sand (`sediment`: extra scattering, pale, and absorption).
   - **Swash.** The bore runs on up the beach as one front: it leaves the shoreline the moment
     the wave's cycle starts there (its face arrives first; `swash_phase`, the same timing for
     every point it covers), at the bore's own speed √(g H) up the local slope, and climbs like a
     thrown ball to `runup` times the wave's breaking height (at most `uprush` of the period),
     then drains back `backwash` times as slowly. Behind the front the water is a nearly level
     lens: its surface falls by only (1 − `sheet`) of the ground's fall, deep at the shore (the
     bore's own water) and thin at the edge, dipping under the sea's surface seaward of the
     shoreline. Beyond the front it runs on below the ground at a steep angle to it, so a mesh
     puts the waterline cleanly where it crosses the sand and nothing rises out of the sand as the
     front comes. It is capped at the sea's highest reach (a coarse mesh running from the sea
     onto a steep hill stays under it) and joined to the sea's surface over a centimetre, ripples
     riding on both. It carries the bore's foam (a line at the front, lace behind it, still
     clearing), its pattern moved up and down the slope with the front. Sand the last two
     swashes covered shines until it drains; below the mean run-up it stays soaked
     (`SeaSurface::wet`, `shine`).
   - **Water surface** (`kSea`, transparent, `merge_edges`): the filtered normal; the sky mirrored
     by a normal leaned towards the eye by the filtered slope deviation (the facets a rough sea
     shows lean towards the viewer, so the far sea stays darker than the sky at the horizon); a
     Beckmann sun glint whose width holds that variance (sparkles near the eye, a glitter path far
     off); light through thin crests; foam as a lace of bubbles (cellular F2 − F1 at three sizes
     over a warped lattice) whose holes close as coverage grows, translucent when thin. It
     transmits `1 − fresnel` of what lies under it. Over water deeper than `see_depth` it turns
     opaque with the light an endless column scatters up (`sea_deep_colour`): grazing rays far
     out would never reach a seabed, and none is needed there.
   - **Under the surface** (`sea_underwater`, in `shade_point`, for any opaque material whose
     point lies below `level + max_rise`): the surface above (without chop) gives a first depth;
     the view ray is refracted (Snell) to where it leaves the water, where the full surface
     (ripples included) sets the depth and the slope that bends the view: `kCoast` looks its
     patterns up there (`SeaAt::ox, oz`), so sand ripples and caustics swim with the surface. The
     key light reaching the point is attenuated per channel along its refracted path
     (Beer–Lambert, absorption + scattering), times the surface's fresnel and the caustics;
     diffuse daylight along a mean cosine; the view along its refracted path; and single
     scattering of sun and sky light into the view, integrated in closed form for light that
     decays with depth (the transmittances share their exponentials).
   - **Caustics** (`sea_caustics`): sunlight entering a surface of slope g at depth D lands
     (1 − 1/ior) D g away (small slopes), so the seabed's irradiance is 1 / |det(I + κ H)| with H
     the surface's Hessian and κ = (1 − 1/ior) D. One fixed-point step finds the entry point; the
     determinant is softened for the sun's size and the depth; ripples only (the chop's curvature
     is two orders of magnitude smaller). The mean of that over a patch depends on depth (past the
     focus one entry point stands for several), so `sea_finish` measures it per 0.25 m of depth
     and the factor is normalized by it: light is moved around, not added (tested). It fades out
     with depth and footprint. `caustic_scale` S casts the net of the ripples scaled up by S (a
     surface scaled by S casts at depth S d the caustics of the original at d, scaled): a coarser
     net than the ripples' own. Broken water (the surface's `turbulence`) focuses up to
     1 + `kRoughFocus` times as strongly, so a net flares under the bore within the swash's
     10–20 cm, where calm ripples barely focus, and fades as the swash calms and thins; a film
     under 4 cm stays evenly lit.
   - **Coast ground** (`kCoast`): dry sand with grain, specks and trodden relief; wet sand darker
     and, while a film drains, mirroring the sky; sand ripple marks and a meandering seagrass bank
     under water; scrub and rock on the hills.

## Threading model

`JobSystem` is a fork-join pool: N-1 workers + the calling thread. `parallel_for` publishes a batch
(function pointer + context, no allocation), all threads pull chunk indices from one atomic counter,
and the caller blocks until all workers have left the batch. It is deliberately minimal; see
`docs/ROADMAP.md` for planned improvements (spinning before sleeping, pipelining stages across frames).

## Memory

- Framebuffer planes are 64-byte aligned and padded to whole tiles, so block loops never need
  edge-of-screen branches.
- Shadow maps (`Pipeline::shadow_depth_`: sun cascades, 4 MiB per 1024² cascade, then 6 faces
  per shadowed point light, 1.5 MiB per light at 256²) use the same tiled block-linear layout as
  framebuffer depth.
- With 4x MSAA, three extra depth planes and three extra visibility planes (samples 1–3) of the same
  size and layout: 22.5 MiB at 1280×720.
- Transparent fragment lists (count, then 4 layers of depth, id and sample mask) take 148 KiB per
  tile that has transparent triangles binned, allocated only for those tiles.
- Coloured shadows: 64 KiB (depth plus r, g, b transmittance) per sun-cascade tile that transparent
  casters touch (castle: 30–60 tiles, 2–4 MiB).
- Light shafts: seven half-resolution planes (raw and filtered r, g, b, view depth), 1.4 MiB each at
  1280×720.
- Full-precision colour: three float planes, 11.3 MiB at 1280×720. Bloom levels: r, g, b plus a
  blur row buffer each, about 2 × 1/3 of that (level 0 is a quarter of the pixels).
- SSAO planes (raw AO, filtered AO, view depth) are half resolution, linear rows of
  `stride / 2` floats, 1.4 MiB each at 1280×720.
- Colour is linear (row `stride`) for presentation. Depth and visibility are **tiled block-linear**:
  tiles of 64×64 stored contiguously, 8×8 blocks contiguous inside a tile, pixels row-major inside a
  block. Use `Framebuffer::tiled_index` / `depth_at` / `visibility_at` to address them; never assume
  `y * stride + x` for those planes.
- Cached static shadows: (T + 2)² tiles per sun cascade, T = resolution / 64 (5.3 MiB per 1024²
  cascade), plus the scratch of rendering the tiles that enter.
- Textured setups: 48 bytes (`CardSetup`) beside each textured `TriSetup`, in per-chunk arrays
  that exist only in frames with textured instances. Textures are built at construction: about
  4/3 × 7 bytes per texel with normals (forest: a 1024×512 shoot atlas and five 512×512 tree
  atlases, ~12 MiB).
- Sea shore fields: five float planes per node (`coast`: a 0.4 m and a 2.5 m grid, ~0.55 M nodes
  each, ~21 MiB), built at construction.
- Per-frame buffers (`AlignedArray`, cleared `std::vector`s) keep their capacity: no allocation in
  steady state.

## Determinism

Frame output is a pure function of (scene, time, resolution). Thread count affects only scheduling.
The `determinism_across_thread_counts` test renders with 1, 5 and 8 threads and compares hashes.
Compiler/flag/arch differences may legitimately change hashes (e.g. FMA contraction), so hashes are
compared within one build, never stored as golden values across platforms.
