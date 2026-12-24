# LLM prompt and prior bank (stored historical records)

Every item is copied from the stored request / response files; no API call was made in Stage 12 (2026-12-24T11:44:25+07:00).

- Model string returned by the provider: `gpt-6.1-terra`. Internal version behind this name: UNVERIFIED (not exposed by the provider).
- Requests: 64 generation, 64 review, 1 regeneration. Review verdicts: {'CONSISTENT': 60, 'MINOR_ISSUES': 3, 'MAJOR_CONTRADICTION': 1}.
- Request parameters: `{"max_output_tokens": 2500, "model": "gpt-6.1-terra", "reasoning": {"effort": "medium"}, "store": false}`
- Pairs: Toronto-3D 28, Paris-Lille-3D 36; vector dimension 10 (feature groups).
- Content sent: class names with generic definitions, feature-group definitions, sensing assumption, rating scale. No points, labels, statistics or predictions.

## From rating to weight

1. Integer ratings r in {0..4} per unordered pair and group.
2. v = (r - 2) / 2; v = v - mean over the 10 groups; P = v / max(1, max|v|).
3. P[c1, c2] = P[c2, c1]: **the prior does not distinguish the Top-1 / Top-2 order**. Order enters only through the class embeddings.
4. log w = alpha * (tanh(a) - mean tanh(a)) + gamma * P; weights multiply the standardised columns of each group.
5. The ratings are assumed relevances, not measured feature importances.

## System instructions (verbatim)

```text
You are a domain knowledge assistant for urban LiDAR XYZ-only semantic segmentation.
Given two object classes and a list of interpretable geometric and contextual feature groups, assess which groups could
help distinguish the two classes under realistic sensing conditions.
Consider typical geometry, shape and spatial extent, relative height, surface structure, multi-scale neighbourhood
relationships, predicted semantic context, common exceptions, ambiguous or indistinguishable situations, and the
limitations of XYZ-only sensing (local neighbourhoods often show only part of an object).
Return exactly one ordinal relevance rating (0-4, scale given in the input) for every feature group, each with a short
reason (at most 30 words). Use the full scale where justified; be conservative when the pair is intrinsically hard to
separate with XYZ geometry.
Rules: do not classify any individual point; do not estimate or invent dataset feature distributions, measurements or
statistics; do not treat a typical class property as a universal law; do not claim access to colour, intensity,
reflectance, imagery or material information (list such cues under unobservable_cues instead). Echo pair_id exactly.
Give concise justifications and limitations only (no step-by-step reasoning in the output).
```

## User message (verbatim, first request)

```json
{
 "class_a": {
  "definition": "Drivable road surface (asphalt or concrete), including its unpainted parts.",
  "name": "Road"
 },
 "class_b": {
  "definition": "Painted markings on the road surface (lane lines, arrows, crosswalk stripes); physically a thin paint layer lying on the road.",
  "name": "Road_marking"
 },
 "feature_groups": [
  {
   "computation": "(l1 - l2) / l1 of the covariance eigenvalues of the k nearest voxels",
   "derived_from": "XYZ geometry",
   "group_id": "linearity",
   "meaning": "how line-like / elongated the local structure is (wires, thin poles)"
  },
  {
   "computation": "(l2 - l3) / l1",
   "derived_from": "XYZ geometry",
   "group_id": "planarity",
   "meaning": "how flat / surface-like the local structure is (ground, facades, car bodies)"
  },
  {
   "computation": "scattering l3/l1, omnivariance (e1 e2 e3)^(1/3), eigenentropy -sum e ln e, change of curvature e3",
   "derived_from": "XYZ geometry",
   "group_id": "scattering",
   "meaning": "volumetric, irregular spread of points (foliage, people, clutter)"
  },
  {
   "computation": "verticality 1 - |n_z| (normal = eigenvector of l3) and |v1_z| (principal axis)",
   "derived_from": "XYZ geometry",
   "group_id": "orientation",
   "meaning": "whether local surfaces are vertical/horizontal and whether the dominant direction is vertical"
  },
  {
   "computation": "log sqrt(l1), log sqrt(l2), log sqrt(l3)",
   "derived_from": "XYZ geometry",
   "group_id": "local_extent",
   "meaning": "size of the local neighbourhood along its three principal directions (thickness across the thinnest direction)"
  },
  {
   "computation": "log distance to the k-th neighbour, log mean neighbour distance, log voxel count in the 2 m xy column",
   "derived_from": "XYZ geometry",
   "group_id": "density",
   "meaning": "local sampling density / point spacing (depends on range to the scanner and on surface orientation)"
  },
  {
   "computation": "z - min z, max z - z, z - mean z within the k nearest voxels",
   "derived_from": "XYZ geometry",
   "group_id": "local_vertical_offset",
   "meaning": "vertical position of a point inside its small neighbourhood (top / bottom / middle of a local structure)"
  },
  {
   "computation": "z - min z and max z - z in the 2 m xy column, z - min z in the 5 m xy column",
   "derived_from": "XYZ geometry",
   "group_id": "column_height",
   "meaning": "elevation above the lowest point of the surrounding vertical column (approx. height above ground) and distance below the highest point"
  },
  {
   "computation": "mean predicted class-probability vector of the 16 / 32 nearest other voxels (frozen backbone)",
   "derived_from": "predictions of a frozen XYZ-only segmentation network (not ground truth)",
   "group_id": "semantic_context",
   "meaning": "which classes the frozen model predicts in the surrounding neighbourhood"
  },
  {
   "computation": "fraction of the 16 / 32 neighbours predicted as the centre's top-1 / top-2 class and their mean probability of top-1 / top-2",
   "derived_from": "predictions of a frozen XYZ-only segmentation network (not ground truth)",
   "group_id": "candidate_support",
   "meaning": "how strongly the neighbourhood supports each of the two candidate classes"
  }
 ],
 "pair_id": "Road__Road_marking",
 "rating_scale": {
  "0": "not useful or not observable",
  "1": "weakly useful",
  "2": "moderately useful",
  "3": "strongly useful",
  "4": "highly useful"
 },
 "sensing": "Urban street scenes captured by a vehicle-mounted mobile laser scanner. Only XYZ coordinates are available (no colour, no intensity/reflectance, no imagery, no return number). Points are subsampled to roughly 6 cm. Every point is described by the feature groups below, computed from small local neighbourhoods (its 16 and 32 nearest points) or from vertical xy columns (2 m and 5 m cells), plus summaries of the predictions of a frozen XYZ-only segmentation network. A refinement model uses these groups to decide between two candidate classes for points on which the base network is uncertain; your ratings will weight the groups for that decision.",
 "task": "rate feature-group relevance for distinguishing two urban object classes"
}
```

## Response format (verbatim)

```json
{
 "format": {
  "type": "json_schema",
  "name": "cpar_semantic_prior",
  "strict": true,
  "schema": {
   "type": "object",
   "properties": {
    "pair_id": {
     "type": "string"
    },
    "feature_relevance": {
     "type": "object",
     "properties": {
      "linearity": {
       "type": "object",
       "properties": {
        "rating": {
         "type": "integer",
         "enum": [
          0,
          1,
          2,
          3,
          4
         ]
        },
        "reason": {
         "type": "string"
        }
       },
       "required": [
        "rating",
        "reason"
       ],
       "additionalProperties": false
      },
      "planarity": {
       "type": "object",
       "properties": {
        "rating": {
         "type": "integer",
         "enum": [
          0,
          1,
          2,
          3,
          4
         ]
        },
        "reason": {
         "type": "string"
        }
       },
       "required": [
        "rating",
        "reason"
       ],
       "additionalProperties": false
      },
      "scattering": {
       "type": "object",
       "properties": {
        "rating": {
         "type": "integer",
         "enum": [
          0,
          1,
          2,
          3,
          4
         ]
        },
        "reason": {
         "type": "string"
        }
       },
       "required": [
        "rating",
        "reason"
       ],
       "additionalProperties": false
      },
      "orientation": {
       "type": "object",
       "properties": {
        "rating": {
         "type": "integer",
         "enum": [
          0,
          1,
          2,
          3,
          4
         ]
        },
        "reason": {
         "type": "string"
        }
       },
       "required": [
        "rating",
        "reason"
       ],
       "additionalProperties": false
      },
      "local_extent": {
       "type": "object",
       "properties": {
        "rating": {
         "type": "integer",
         "enum": [
          0,
          1,
          2,
          3,
          4
         ]
        },
        "reason": {
         "type": "string"
        }
       },
       "required": [
        "rating",
        "reason"
       ],
       "additionalProperties": false
      },
      "density": {
       "type": "object",
       "properties": {
        "rating": {
         "type": "integer",
         "enum": [
          0,
          1,
          2,
          3,
          4
         ]
        },
        "reason": {
         "type": "string"
        }
       },
       "required": [
        "rating",
        "reason"
       ],
       "additionalProperties": false
      },
      "local_vertical_offset": {
       "type": "object",
       "properties": {
        "rating": {
         "type": "integer",
         "enum": [
          0,
          1,
          2,
          3,
          4
         ]
        },
        "reason": {
         "type": "string"
        }
       },
       "required": [
        "rating",
        "reason"
       ],
       "additionalProperties": false
      },
      "column_height": {
       "type": "object",
       "properties": {
        "rating": {
         "type": "integer",
         "enum": [
          0,
          1,
          2,
          3,
          4
         ]
        },
        "reason": {
         "type": "string"
        }
       },
       "required": [
        "rating",
        "reason"
       ],
       "additionalProperties": false
      },
      "semantic_context": {
       "type": "object",
       "properties": {
        "rating": {
         "type": "integer",
         "enum": [
          0,
          1,
          2,
          3,
          4
         ]
        },
        "reason": {
         "type": "string"
        }
       },
       "required": [
        "rating",
        "reason"
       ],
       "additionalProperties": false
      },
      "candidate_support": {
       "type": "object",
       "properties": {
        "rating": {
         "type": "integer",
         "enum": [
          0,
          1,
          2,
          3,
          4
         ]
        },
        "reason": {
         "type": "string"
        }
       },
       "required": [
        "rating",
        "reason"
       ],
       "additionalProperties": false
      }
     },
     "required": [
      "linearity",
      "planarity",
      "scattering",
      "orientation",
      "local_extent",
      "density",
      "local_vertical_offset",
      "column_height",
      "semantic_context",
      "candidate_support"
     ],
     "additionalProperties": false
    },
    "xyz_distinguishability": {
     "type": "string",
     "enum": [
      "LOW",
      "MODERATE",
      "HIGH",
      "INSUFFICIENT_EVIDENCE"
     ]
    },
    "limitations": {
     "type": "array",
     "items": {
      "type": "string"
     },
     "maxItems": 4
    },
    "unobservable_cues": {
     "type": "array",
     "items": {
      "type": "string"
     },
     "maxItems": 6
    }
   },
   "required": [
    "pair_id",
    "feature_relevance",
    "xyz_distinguishability",
    "limitations",
    "unobservable_cues"
   ],
   "additionalProperties": false
  }
 }
}
```

## Review instructions (verbatim)

```text
You are a careful reviewer of a semantic-prior entry for urban LiDAR XYZ-only segmentation.
The entry rates how useful each interpretable feature group is for distinguishing two object classes (0-4 scale).
Check: (1) is the reasoning physically plausible; (2) do the ratings match the given feature-group definitions;
(3) does the entry rely on sensing modalities that are unavailable (colour, intensity, reflectance, imagery, material);
(4) do strongly rated groups (3-4) have a meaningful explanation; (5) do stated exceptions contradict absolute claims;
(6) does it confuse local neighbourhood geometry with complete-object geometry.
Return the boolean checks, a verdict (CONSISTENT, MINOR_ISSUES, or MAJOR_CONTRADICTION when a rating is clearly
implausible or based on an unavailable modality), the feature groups whose ratings are questionable, and at most five
short issue statements. Echo pair_id exactly. Do not rewrite the entry; give no step-by-step reasoning.
```

## Class definitions sent

### Toronto-3D

| class | definition |
|---|---|
| Road | Drivable road surface (asphalt or concrete), including its unpainted parts. |
| Road_marking | Painted markings on the road surface (lane lines, arrows, crosswalk stripes); physically a thin paint layer lying on the road. |
| Natural | Vegetation: trees, shrubs, hedges, grass and other plants. |
| Building | Building structures, mainly facades and roof edges visible from the street. |
| Utility_line | Overhead power, telephone or tram cables and wires. |
| Pole | Vertical poles: utility poles, lamp posts, traffic-light and sign poles, with small attached parts. |
| Car | Cars and other road vehicles, parked or moving. |
| Fence | Fences, railings and similar thin vertical barriers along streets or properties. |

### Paris-Lille-3D

| class | definition |
|---|---|
| Ground | Ground surfaces: roads, sidewalks, curbs, parking areas and other terrain. |
| Building | Buildings, mainly facades and walls of building structures. |
| Pole | Poles, road signs and traffic lights, including lamp posts. |
| Bollard | Bollards and small poles: short posts placed along sidewalks or roads. |
| Trash_can | Trash cans and litter bins on the street. |
| Barrier | Barriers: low walls, fences, guard rails, road barriers and similar separators. |
| Pedestrian | People walking or standing in the street. |
| Car | Cars and other road vehicles, parked or moving. |
| Natural | Natural vegetation: trees, bushes, potted plants and grass. |

## Rating scale

| rating | meaning |
|---|---|
| 0 | not useful or not observable |
| 1 | weakly useful |
| 2 | moderately useful |
| 3 | strongly useful |
| 4 | highly useful |

## Example pairs (ratings)

| dataset | pair | linearity | planarity | scattering | orientation | local_extent | density | local_vertical_offset | column_height | semantic_context | candidate_support |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | Road__Road_marking | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 1 | 1 |
| Toronto-3D | Building__Fence | 3 | 2 | 1 | 1 | 2 | 1 | 1 | 3 | 3 | 2 |
| Toronto-3D | Pole__Fence | 3 | 3 | 1 | 2 | 3 | 1 | 1 | 2 | 3 | 3 |
| Paris-Lille-3D | Building__Barrier | 2 | 2 | 1 | 1 | 2 | 1 | 1 | 3 | 3 | 2 |
| Paris-Lille-3D | Pole__Bollard | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 3 | 2 | 2 |
| Paris-Lille-3D | Barrier__Car | 2 | 2 | 2 | 2 | 2 | 1 | 1 | 2 | 3 | 3 |

Full bank: `LLM_PRIOR_BANK.json`, `prior_bank/LLM_PRIOR_BANK.csv`; heatmaps in `prior_bank/`.
