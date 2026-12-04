/**
 * URBANCOOL AI - STAGE 05: 2022-2025 MULTI-YEAR PILOT
 *
 * Google Earth Engine JavaScript Code Editor.
 * Standalone script: DO NOT append to Stage 01-04 code.
 *
 * Reconstructed from the Stage 05 script used in the conversation.
 * Optimized export workflow: separate tasks per year to avoid computing
 * a 4-year integrated FeatureCollection in a single Console request.
 *
 * Reproduction target (previously observed in Earth Engine):
 *   308 fixed 500 m pilot cells x 4 months x 4 years = 4,928 rows.
 * Results must be re-verified by actually running the script.
 *
 * Research project: urbancool-ai-huit-2026
 * Scope: PILOT 5 km radius, NOT full HCMC after 2025 merger.
 */

// ================== CONFIGURATION ==================
var START_YEAR = 2022;
var END_YEAR = 2025;
var FIRST_MONTH = 1;
var LAST_MONTH = 4;
var GRID_METERS = 500;
var QC_COVERAGE = 0.80;

var aoi = ee.Geometry.Point([106.70, 10.78]).buffer(5000);
var utm = ee.Projection('EPSG:32648');
var firstDate = ee.Date.fromYMD(START_YEAR, FIRST_MONTH, 1);
var lastDate = ee.Date.fromYMD(END_YEAR, LAST_MONTH, 1).advance(1, 'month');
var years = ee.List.sequence(START_YEAR, END_YEAR);
var months = ee.List.sequence(FIRST_MONTH, LAST_MONTH);

Map.centerObject(aoi, 11);
Map.addLayer(aoi, {color: 'white'}, 'Pilot AOI', false);

// ================== FIXED 500 m GRID ==================
// Preserve the pilot grid construction to maintain compatibility with
// previous 308-cell CSV records. A full-city grid will need its own verified
// boundary and stable-origin grid lineage mapping.
var grid = aoi.coveringGrid({proj: utm, scale: GRID_METERS}).map(function(f) {
  var xy = f.geometry().centroid(1).transform(utm, 1).coordinates();
  var x = ee.Number(xy.get(0)).divide(GRID_METERS).floor();
  var y = ee.Number(xy.get(1)).divide(GRID_METERS).floor();
  var geom = f.geometry().intersection(aoi, ee.ErrorMargin(1));
  return ee.Feature(geom, {
    cell_id: x.format('%d').cat('_').cat(y.format('%d')),
    area_m2: geom.area(1)
  });
}).filter(ee.Filter.gte('area_m2', 125000));

print('S05 - Grid cells (expected 308):', grid.size());
print('S05 - Expected rows (expected 4928):',
  grid.size().multiply(END_YEAR - START_YEAR + 1)
    .multiply(LAST_MONTH - FIRST_MONTH + 1));
Map.addLayer(grid.style({
  color: 'FFFFFF', fillColor: '00000000', width: 1
}), {}, 'Pilot grid 500m', false);

// ================== LANDSAT 8/9 ==================
function loadLandsat(asset) {
  return ee.ImageCollection(asset)
    .filterBounds(aoi)
    .filterDate(firstDate, lastDate)
    .filter(ee.Filter.calendarRange(FIRST_MONTH, LAST_MONTH, 'month'))
    .filter(ee.Filter.eq('PROCESSING_LEVEL', 'L2SP'));
}

function prepareLST(image) {
  var qa = image.select('QA_PIXEL');
  // QA bits 0-5: fill, dilated cloud, cirrus, cloud, shadow, snow.
  var clear = qa.bitwiseAnd(63).eq(0);
  var notSaturated = image.select('QA_RADSAT').eq(0);
  return image.select('ST_B10')
    .multiply(0.00341802).add(149.0).subtract(273.15)
    .rename('LST_C')
    .updateMask(clear)
    .updateMask(notSaturated)
    .copyProperties(image, ['system:time_start']);
}

var l8 = loadLandsat('LANDSAT/LC08/C02/T1_L2');
var l9 = loadLandsat('LANDSAT/LC09/C02/T1_L2');
var landsat = l8.merge(l9).map(prepareLST);
print('S05 - Landsat 8 scenes:', l8.size());
print('S05 - Landsat 9 scenes:', l9.size());

// ================== DYNAMIC WORLD + WORLDPOP ==================
var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterBounds(aoi)
  .filterDate(firstDate, lastDate)
  .filter(ee.Filter.calendarRange(FIRST_MONTH, LAST_MONTH, 'month'));
var worldpop = ee.ImageCollection('WorldPop/GP/100m/R2025A/v1/pop')
  .filter(ee.Filter.eq('country', 'VNM'))
  .filter(ee.Filter.gte('year', START_YEAR))
  .filter(ee.Filter.lte('year', END_YEAR))
  .filterBounds(aoi);

print('S05 - Dynamic World scenes:', dw.size());
print('S05 - WorldPop year images (expected 4):', worldpop.size());
print('S05 - WorldPop IDs:', worldpop.aggregate_array('system:index'));

// Empty image placeholders are masked: missing satellite observations
// must never be treated as observed LST or valid land-cover probabilities.
var emptyLST = ee.Image.constant(0).rename('lst_c')
  .updateMask(ee.Image.constant(0));
var emptyDW = ee.Image.constant([0, 0])
  .rename(['tree_prob', 'built_prob'])
  .updateMask(ee.Image.constant(0));

// ================== MONTHLY GRID FEATURES ==================
function buildMonthlyGrid(year, month) {
  year = ee.Number(year);
  month = ee.Number(month);
  var begin = ee.Date.fromYMD(year, month, 1);
  var finish = begin.advance(1, 'month');
  var l = landsat.filterDate(begin, finish);
  var d = dw.filterDate(begin, finish);

  var lst = ee.Image(ee.Algorithms.If(
    l.size().gt(0), l.median().rename('lst_c'), emptyLST));
  var lstObs = ee.Image(ee.Algorithms.If(
    l.size().gt(0), l.count().unmask(0).rename('lst_obs'),
    ee.Image.constant(0).rename('lst_obs')));
  var fracLST = lstObs.gte(1).toFloat().rename('frac_lst_valid');
  var fracObs3 = lstObs.gte(3).toFloat().rename('frac_obs_ge3');

  var dwProb = ee.Image(ee.Algorithms.If(
    d.size().gt(0),
    d.select(['trees', 'built']).mean().rename(['tree_prob', 'built_prob']),
    emptyDW));
  var dwObs = ee.Image(ee.Algorithms.If(
    d.size().gt(0),
    d.select('trees').count().unmask(0).rename('dw_obs'),
    ee.Image.constant(0).rename('dw_obs')));
  var fracDW = dwObs.gte(1).toFloat().rename('frac_dw_valid');

  var stack = lst.addBands(lstObs)
    .addBands(fracLST).addBands(fracObs3)
    .addBands(dwProb).addBands(dwObs).addBands(fracDW);

  // Pilot aggregation scale is 30 m. Dynamic World imagery is 10 m native;
  // do not interpret tree_prob as an observed fractional tree-cover area.
  return stack.reduceRegions({
    collection: grid,
    reducer: ee.Reducer.mean(),
    crs: utm,
    scale: 30,
    tileScale: 4
  }).map(function(f) {
    return f.set({
      year: year,
      month: month,
      landsat_scenes: l.size(),
      dw_scenes: d.size()
    });
  });
}

// ================== ANNUAL WORLDPOP ==================
// WorldPop 'population' is estimated persons per source pixel.
// Use SUM, not MEAN. Existing Earth Engine reduceRegions outputs are
// explicitly named 'sum' and 'count' in this workflow.
var popReducer = ee.Reducer.sum().combine({
  reducer2: ee.Reducer.count(), sharedInputs: true
});

function buildPopulationGrid(year) {
  year = ee.Number(year);
  var selected = worldpop.filter(ee.Filter.eq('year', year));
  var noPopulation = ee.Image.constant(0).rename('population')
    .updateMask(ee.Image.constant(0));
  var pop = ee.Image(ee.Algorithms.If(
    selected.size().gt(0),
    ee.Image(selected.first()).select('population'),
    noPopulation
  ));
  var popProj = pop.projection();
  return pop.reduceRegions({
    collection: grid,
    reducer: popReducer,
    crs: popProj,
    scale: popProj.nominalScale(),
    tileScale: 4
  }).map(function(f) {
    return f.set({
      year: year,
      population: f.get('sum'),
      population_valid_pixels: f.get('count')
    });
  });
}

// ================== JOIN + QC ==================
var matchingKeys = ee.Filter.and(
  ee.Filter.equals({leftField: 'cell_id', rightField: 'cell_id'}),
  ee.Filter.equals({leftField: 'year', rightField: 'year'})
);

var exportColumns = [
  'cell_id', 'year', 'month', 'area_m2',
  'lst_c', 'lst_obs', 'frac_lst_valid', 'frac_obs_ge3',
  'tree_prob', 'built_prob', 'dw_obs', 'frac_dw_valid',
  'landsat_scenes', 'dw_scenes', 'population',
  'population_valid_pixels', 'qc_status', 'qc_pass', 'qc_threshold'
];

function integrateYear(year) {
  // Keep work for a single year inside one Export task rather than
  // executing 4 years of expensive reduceRegions in a Console print.
  var yearMonthly = ee.FeatureCollection(
    months.map(function(month) {
      return buildMonthlyGrid(ee.Number(year), ee.Number(month));
    })
  ).flatten();
  var yearPopulation = buildPopulationGrid(ee.Number(year));
  var joined = ee.FeatureCollection(
    ee.Join.saveFirst('wp_match').apply({
      primary: yearMonthly,
      secondary: yearPopulation,
      condition: matchingKeys
    })
  );

  return joined.map(function(f) {
    var wp = ee.Feature(f.get('wp_match'));
    var noLST = ee.Algorithms.IsEqual(f.get('lst_c'), null);
    var enoughCoverage = ee.Number(f.get('frac_obs_ge3'))
      .gte(QC_COVERAGE);
    var status = ee.String(ee.Algorithms.If(
      noLST, 'NO_LST',
      ee.Algorithms.If(enoughCoverage, 'PASS_PILOT', 'LOW_COVERAGE')
    ));
    var pass = ee.Number(ee.Algorithms.If(
      noLST, 0, ee.Algorithms.If(enoughCoverage, 1, 0)
    ));
    return f.set({
      population: wp.get('population'),
      population_valid_pixels: wp.get('population_valid_pixels'),
      qc_status: status,
      qc_pass: pass,
      qc_threshold: QC_COVERAGE
    }).select(exportColumns);
  });
}

// ================== MONTHLY SCENE INVENTORY ==================
// Lightweight metadata table; no additional pixel reductions.
var sceneSummary = ee.FeatureCollection(
  years.map(function(year) {
    return ee.FeatureCollection(months.map(function(month) {
      var yr = ee.Number(year);
      var mo = ee.Number(month);
      var begin = ee.Date.fromYMD(yr, mo, 1);
      var finish = begin.advance(1, 'month');
      return ee.Feature(null, {
        year: yr,
        month: mo,
        landsat_scenes: landsat.filterDate(begin, finish).size(),
        dw_scenes: dw.filterDate(begin, finish).size()
      });
    }));
  })
).flatten();

// ================== EXPORT TASKS ==================
// Four annual tasks, each 308 cells * 4 months = 1,232 expected rows.
// Tasks are CREATED here; they are not submitted until Run in Tasks tab.
[2022, 2023, 2024, 2025].forEach(function(year) {
  var exportName = 'UrbanCool_' + year + '_Grid500m_Integrated_QC';
  Export.table.toDrive({
    collection: integrateYear(year),
    description: exportName,
    fileNamePrefix: exportName,
    folder: 'UrbanCool_AI',
    fileFormat: 'CSV',
    selectors: exportColumns
  });
  print('Created export task for year:', year);
});

// Optional auxiliary tasks, also started manually in Tasks.
var yearlyPopulation = ee.FeatureCollection(
  years.map(function(year) { return buildPopulationGrid(year); })
).flatten();

Export.table.toDrive({
  collection: yearlyPopulation,
  description: 'UrbanCool_2022_2025_WorldPop_Grid500m',
  folder: 'UrbanCool_AI',
  fileFormat: 'CSV',
  selectors: ['cell_id', 'year', 'area_m2',
    'population', 'population_valid_pixels']
});

Export.table.toDrive({
  collection: sceneSummary,
  description: 'UrbanCool_2022_2025_Monthly_Scene_Counts',
  folder: 'UrbanCool_AI',
  fileFormat: 'CSV',
  selectors: ['year', 'month', 'landsat_scenes', 'dw_scenes']
});

print('Stage 05: 4 yearly export tasks + WorldPop + scene inventory created.');
print('Run tasks individually from Tasks tab. Validate the exported CSVs.');
