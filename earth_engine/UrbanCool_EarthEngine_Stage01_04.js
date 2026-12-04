/**
 * UrbanCool AI - Google Earth Engine (Stage 01-04)
 * Landsat 8/9 + Dynamic World + WorldPop 2024
 * Pilot AOI: 5 km radius near central Ho Chi Minh City
 * Period: January-April 2024; grid: 500 m, UTM 48N
 *
 * Paste ALL of this script into a NEW Earth Engine Code Editor script.
 * Do not append it to the old script, to avoid duplicate variables/tasks.
 */

// ================== CONFIGURATION ==================
var YEAR = 2024;
var FIRST_MONTH = 1;
var LAST_MONTH = 4;
var aoi = ee.Geometry.Point([106.70, 10.78]).buffer(5000);
var proj = ee.Projection('EPSG:32648');
var startDate = ee.Date.fromYMD(YEAR, FIRST_MONTH, 1);
var endDate = ee.Date.fromYMD(YEAR, LAST_MONTH, 1).advance(1, 'month');

Map.centerObject(aoi, 11);
Map.addLayer(aoi, {color: 'white'}, 'AOI - 5 km', false);

// ================== STAGE 01: LANDSAT ==================
function loadLandsat(id) {
  return ee.ImageCollection(id)
    .filterBounds(aoi)
    .filterDate(startDate, endDate)
    .filter(ee.Filter.eq('PROCESSING_LEVEL', 'L2SP'));
}

var l8 = loadLandsat('LANDSAT/LC08/C02/T1_L2');
var l9 = loadLandsat('LANDSAT/LC09/C02/T1_L2');

function prepareLST(image) {
  var qa = image.select('QA_PIXEL');
  // QA_PIXEL bits 0-5: fill, dilated cloud, cirrus, cloud, shadow, snow.
  var clear = qa.bitwiseAnd(63).eq(0);
  var noSaturation = image.select('QA_RADSAT').eq(0);

  var lst = image.select('ST_B10')
    .multiply(0.00341802)
    .add(149.0)
    .subtract(273.15)
    .rename('LST_C');

  return lst.updateMask(clear)
    .updateMask(noSaturation)
    .copyProperties(image, ['system:time_start']);
}

var collection = l8.merge(l9).map(prepareLST);
var medianLST = collection.median();
var validCount = collection.select('LST_C').count()
  .unmask(0).rename('valid_count');

print('STAGE 01 - Landsat 8 scenes:', l8.size());
print('STAGE 01 - Landsat 9 scenes:', l9.size());
print('STAGE 01 - Total Landsat scenes:', collection.size());

function overallCoverage(minObservations) {
  var result = validCount.gte(minObservations)
    .rename('cover').reduceRegion({
      reducer: ee.Reducer.mean(),
      geometry: aoi,
      scale: 90,
      maxPixels: 1e8,
      tileScale: 4
    });
  return ee.Number(result.get('cover')).multiply(100);
}

print('STAGE 01 - Coverage >= 1 (%):', overallCoverage(1));
print('STAGE 01 - Coverage >= 3 (%):', overallCoverage(3));
print('STAGE 01 - Coverage >= 5 (%):', overallCoverage(5));

Map.addLayer(medianLST.clip(aoi), {
  min: 20, max: 45,
  palette: ['blue', 'cyan', 'yellow', 'orange', 'red']
}, 'Landsat LST (C)', true);
Map.addLayer(validCount.clip(aoi), {
  min: 0, max: 12,
  palette: ['black', 'red', 'yellow', 'green']
}, 'Landsat valid observations', false);

// ================== STAGE 02: MONTHLY QC + DYNAMIC WORLD ==================
var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterBounds(aoi)
  .filterDate(startDate, endDate);

print('STAGE 02 - Dynamic World scenes:', dw.size());

var months = ee.List.sequence(FIRST_MONTH, LAST_MONTH);
var monthlyQC = ee.FeatureCollection(months.map(function(month) {
  month = ee.Number(month);
  var begin = ee.Date.fromYMD(YEAR, month, 1);
  var finish = begin.advance(1, 'month');
  var subset = collection.filterDate(begin, finish);
  var cnt = subset.count().unmask(0).rename('cnt');

  var coverStats = cnt.gte(1).rename('cover1')
    .addBands(cnt.gte(3).rename('cover3'))
    .reduceRegion({
      reducer: ee.Reducer.mean(),
      geometry: aoi,
      scale: 90,
      maxPixels: 1e8,
      tileScale: 4
    });

  var obsStats = cnt.reduceRegion({
    reducer: ee.Reducer.percentile([10, 50, 90]),
    geometry: aoi,
    scale: 90,
    maxPixels: 1e8,
    tileScale: 4
  });

  var lstStats = subset.median().reduceRegion({
    reducer: ee.Reducer.percentile([5, 50, 95]),
    geometry: aoi,
    scale: 90,
    maxPixels: 1e8,
    tileScale: 4
  });

  return ee.Feature(null, {
    year: YEAR,
    month: month,
    landsat_scenes: subset.size(),
    coverage_1_pct: ee.Number(coverStats.get('cover1')).multiply(100),
    coverage_3_pct: ee.Number(coverStats.get('cover3')).multiply(100),
    obs_p10: obsStats.get('cnt_p10'),
    obs_p50: obsStats.get('cnt_p50'),
    obs_p90: obsStats.get('cnt_p90'),
    lst_p5_c: lstStats.get('LST_C_p5'),
    lst_p50_c: lstStats.get('LST_C_p50'),
    lst_p95_c: lstStats.get('LST_C_p95')
  });
}));

print('STAGE 02 - Monthly Landsat QC:', monthlyQC);
monthlyQC.evaluate(function(result, error) {
  if (error) {
    print('STAGE 02 - Monthly QC error:', error);
    return;
  }
  result.features.forEach(function(feature) {
    var x = feature.properties;
    print('MONTH ' + x.month +
      ' | scenes=' + x.landsat_scenes +
      ' | coverage >=1=' + x.coverage_1_pct.toFixed(2) + '%' +
      ' | coverage >=3=' + x.coverage_3_pct.toFixed(2) + '%' +
      ' | obs P50=' + x.obs_p50.toFixed(1) +
      ' | LST P50=' + x.lst_p50_c.toFixed(2) + ' C');
  });
});

var dwObsAll = dw.select('trees').count().unmask(0).rename('dw_obs');
var dwCoverage = dwObsAll.gte(1).rename('cover').reduceRegion({
  reducer: ee.Reducer.mean(),
  geometry: aoi,
  scale: 100,
  maxPixels: 1e8,
  tileScale: 4
});
print('STAGE 02 - DW coverage >=1 (%):',
  ee.Number(dwCoverage.get('cover')).multiply(100));
print('STAGE 02 - DW obs P10/P50/P90:', dwObsAll.reduceRegion({
  reducer: ee.Reducer.percentile([10, 50, 90]),
  geometry: aoi,
  scale: 100,
  maxPixels: 1e8,
  tileScale: 4
}));

Map.addLayer(dw.select('trees').mean().clip(aoi), {
  min: 0, max: 1, palette: ['white', '#006400']
}, 'DW tree probability', false);
Map.addLayer(dw.select('built').mean().clip(aoi), {
  min: 0, max: 1, palette: ['white', '#d73027']
}, 'DW built probability', false);

// ================== STAGE 03: 500M GRID + MONTHLY DATA ==================
var grid = aoi.coveringGrid({proj: proj, scale: 500}).map(function(f) {
  var xy = f.geometry().centroid(1).transform(proj, 1).coordinates();
  var x = ee.Number(xy.get(0)).divide(500).floor();
  var y = ee.Number(xy.get(1)).divide(500).floor();
  var cellGeometry = f.geometry().intersection(aoi, ee.ErrorMargin(1));
  return ee.Feature(cellGeometry, {
    cell_id: x.format('%d').cat('_').cat(y.format('%d')),
    area_m2: cellGeometry.area(1)
  });
}).filter(ee.Filter.gte('area_m2', 125000));

print('STAGE 03 - Grid cells:', grid.size());

function makeMonthlyData(month) {
  month = ee.Number(month);
  var begin = ee.Date.fromYMD(YEAR, month, 1);
  var finish = begin.advance(1, 'month');
  var l = collection.filterDate(begin, finish);
  var d = dw.filterDate(begin, finish);

  var lst = l.median().rename('lst_c');
  var obs = l.count().unmask(0).rename('lst_obs');
  var fracLST = obs.gte(1).toFloat().rename('frac_lst_valid');
  var fracObs3 = obs.gte(3).toFloat().rename('frac_obs_ge3');
  var dwProb = d.select(['trees', 'built']).mean()
    .rename(['tree_prob', 'built_prob']);
  var dwObs = d.select('trees').count().unmask(0).rename('dw_obs');
  var fracDW = dwObs.gte(1).toFloat().rename('frac_dw_valid');

  var stacked = lst.addBands(obs).addBands(fracLST)
    .addBands(fracObs3).addBands(dwProb)
    .addBands(dwObs).addBands(fracDW);

  return stacked.reduceRegions({
    collection: grid,
    reducer: ee.Reducer.mean(),
    crs: proj,
    scale: 30,
    tileScale: 4
  }).map(function(f) {
    return f.set({
      year: YEAR,
      month: month,
      landsat_scenes: l.size(),
      dw_scenes: d.size()
    });
  });
}

var monthlyDataset = ee.FeatureCollection(months.map(makeMonthlyData))
  .flatten();
print('STAGE 03 - Monthly rows:', monthlyDataset.size());
print('STAGE 03 - Monthly sample:', monthlyDataset.limit(3));

Map.addLayer(grid.style({
  color: 'FFFFFF', fillColor: '00000000', width: 1
}), {}, 'UrbanCool grid 500m', false);

// ================== STAGE 04: WORLDPOP 2024 ==================
var wp = ee.ImageCollection('WorldPop/GP/100m/R2025A/v1/pop')
  .filter(ee.Filter.eq('country', 'VNM'))
  .filter(ee.Filter.eq('year', YEAR))
  .filterBounds(aoi);

print('STAGE 04 - WorldPop image count:', wp.size());
print('STAGE 04 - WorldPop image IDs:', wp.aggregate_array('system:index'));

var population = ee.Image(wp.first()).select('population');
var wpProj = population.projection();
var wpScale = wpProj.nominalScale();
print('STAGE 04 - WorldPop nominal scale (m):', wpScale);

// Image.reduceRegion outputs band-prefixed keys; print raw dictionary.
var wpReducer = ee.Reducer.sum().combine({
  reducer2: ee.Reducer.count(),
  sharedInputs: true
});
print('STAGE 04 - AOI population raw stats:', population.reduceRegion({
  reducer: wpReducer,
  geometry: aoi,
  crs: wpProj,
  scale: wpScale,
  maxPixels: 1e8,
  tileScale: 4
}));

// IMPORTANT: In the user's prior run, reduceRegions output properties
// were exactly "sum" and "count", NOT "pop_sum" and "pop_count".
var populationGrid2024 = population.reduceRegions({
  collection: grid,
  reducer: wpReducer,
  crs: wpProj,
  scale: wpScale,
  tileScale: 4
}).map(function(f) {
  return f.set({
    population_2024: f.get('sum'),
    population_valid_pixels: f.get('count')
  });
});

print('STAGE 04 - Actual WorldPop grid columns:',
  ee.Feature(populationGrid2024.first()).propertyNames());
print('STAGE 04 - WorldPop grid cells:', populationGrid2024.size());
print('STAGE 04 - Cells with valid population pixels:',
  populationGrid2024.filter(ee.Filter.gt('count', 0)).size());
print('STAGE 04 - Sum of grid population estimates:',
  populationGrid2024.aggregate_sum('sum'));
print('STAGE 04 - Population sample:', populationGrid2024.limit(3));

Map.addLayer(population.clip(aoi), {
  min: 0, max: 150,
  palette: ['white', 'yellow', 'orange', 'red']
}, 'WorldPop 2024 population', false);

// ================== JOIN: SATELLITE + POPULATION ==================
// Join by cell_id; same 2024 population repeats on each monthly record.
var join = ee.Join.saveFirst({matchKey: 'worldpop_match'});
var joinCondition = ee.Filter.equals({
  leftField: 'cell_id',
  rightField: 'cell_id'
});

var joined = ee.FeatureCollection(join.apply({
  primary: monthlyDataset,
  secondary: populationGrid2024,
  condition: joinCondition
}));

var finalColumns = [
  'cell_id', 'year', 'month', 'area_m2',
  'lst_c', 'lst_obs', 'frac_lst_valid', 'frac_obs_ge3',
  'tree_prob', 'built_prob', 'dw_obs', 'frac_dw_valid',
  'landsat_scenes', 'dw_scenes',
  'population_2024', 'population_valid_pixels'
];

var finalDataset = joined.map(function(f) {
  var matchedPopulation = ee.Feature(f.get('worldpop_match'));
  return f.set({
    population_2024: matchedPopulation.get('population_2024'),
    population_valid_pixels: matchedPopulation.get('population_valid_pixels')
  }).select(finalColumns);
});

print('FINAL - Expected monthly rows: 1232');
print('FINAL - Actual monthly rows:', finalDataset.size());
print('FINAL - Distinct grid cells:',
  finalDataset.aggregate_array('cell_id').distinct().size());
print('FINAL - Rows with LST:',
  finalDataset.filter(ee.Filter.notNull(['lst_c'])).size());
print('FINAL - Rows with population:',
  finalDataset.filter(ee.Filter.notNull(['population_2024'])).size());
print('FINAL - Sample:', finalDataset.limit(3));

// ================== EXPORTS TO GOOGLE DRIVE ==================
// Tasks appear in Earth Engine's Tasks tab. Click Run to start exports.
Export.table.toDrive({
  collection: finalDataset,
  description: 'UrbanCool_2024_Grid500m_Integrated_Pilot',
  folder: 'UrbanCool_AI',
  fileFormat: 'CSV',
  selectors: finalColumns
});

Export.table.toDrive({
  collection: populationGrid2024,
  description: 'UrbanCool_WorldPop_2024_Grid500m',
  folder: 'UrbanCool_AI',
  fileFormat: 'CSV',
  selectors: [
    'cell_id', 'area_m2',
    'population_2024', 'population_valid_pixels'
  ]
});
