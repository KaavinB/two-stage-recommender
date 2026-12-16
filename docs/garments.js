/*
  Flat-lay garment drawings for Next Week's Bag.

  Every H&M article is drawn from its own catalogue fields: product_type_name picks the
  silhouette, colour_group_name the fabric colour, graphical_appearance_name the textile.
  Drawings share one 160 x 196 canvas so plates line up in any grid.

  NWBGarments.render(article, uid) returns an <svg> string. uid must be unique on the page:
  every pattern, gradient and clip id inside the drawing is suffixed with it.
*/
(function (root) {
  "use strict";

  const FABRIC = {
    "Black": "#1B1B1D",
    "Dark Blue": "#1E2E4A",
    "White": "#FBFBF8",
    "Light Pink": "#EBC4CC",
    "Grey": "#8F8F8C",
    "Light Beige": "#E6D8C3",
    "Blue": "#2F5DA8",
    "Red": "#B3202D",
    "Light Blue": "#A9C4E0",
    "Greenish Khaki": "#6E7459",
    "Dark Grey": "#48484A",
    "Off White": "#F3EFE6",
    "Beige": "#D2BFA3",
    "Dark Red": "#7A1E28",
    "Dark Green": "#23402F",
    "Light Grey": "#CACAC6",
    "Pink": "#D98A9C",
    "Yellow": "#E8C23A",
    "Light Orange": "#F0B07E",
    "Yellowish Brown": "#9A6B32",
    "Gold": "#C5A253",
    "Dark Beige": "#A8916E",
    "Light Turquoise": "#A3D5CF",
    "Light Yellow": "#F3E3A0",
    "Dark Orange": "#C8561E",
    "Dark Pink": "#B04466",
    "Green": "#3E7A4E",
    "Orange": "#E07A2E",
    "Other Pink": "#E3A1B5",
    "Silver": "#B9BCC0",
    "Light Green": "#B5CFA0",
    "Dark Yellow": "#C9A227",
    "Light Purple": "#C7B6D9",
    "Dark Turquoise": "#1F6B6A",
    "Turquoise": "#3AA6A0",
    "Dark Purple": "#4B2E5A",
    "Light Red": "#E5767A",
    "Greyish Beige": "#B5AC9C",
    "Other Yellow": "#E9D36A",
    "Purple": "#7A4E9A",
    "Other Orange": "#D98B4F",
    "Other Green": "#7E9B6A",
    "Other Red": "#A9333A",
    "Other": "#9C9890",
    "Bronze/Copper": "#A8693D",
    "Other Blue": "#4F78A8",
    "Other Purple": "#8C6FA8",
    "Transparent": "#E4E8E8",
    "Unknown": "#A7A49C",
    "Other Turquoise": "#5FB3AE",
  };
  // Stitch lines that read on the two most common fabrics, tuned by eye.
  const STITCH = { "Black": "#48484E", "White": "#B8B8B2" };
  const DENIM_TOPSTITCH = "#C9973F";
  const SHIRTING = "#ECEAE4";
  const HARDWARE = "#77736B";

  const SHAPE_BY_TYPE = {
    "Trousers": "trousers",
    "Outdoor trousers": "trousers",
    "Pyjama bottom": "trousers",
    "Leggings/Tights": "leggings",
    "Underwear Tights": "leggings",
    "Long John": "leggings",
    "Shorts": "shorts",
    "Dress": "dress",
    "Night gown": "dress",
    "Underdress": "dress",
    "Jumpsuit/Playsuit": "jumpsuit",
    "Pyjama jumpsuit/playsuit": "jumpsuit",
    "Outdoor overall": "jumpsuit",
    "Sleeping sack": "jumpsuit",
    "Sleep Bag": "jumpsuit",
    "Dungarees": "dungarees",
    "Sweater": "sweater",
    "Cardigan": "cardigan",
    "Hoodie": "hoodie",
    "T-shirt": "tshirt",
    "Top": "tshirt",
    "Kids Underwear top": "tshirt",
    "Pyjama set": "tshirt",
    "Garment Set": "tshirt",
    "Polo shirt": "shirt",
    "Shirt": "shirt",
    "Blouse": "blouse",
    "Vest top": "vesttop",
    "Jacket": "jacket",
    "Blazer": "jacket",
    "Coat": "coat",
    "Robe": "coat",
    "Outdoor Waistcoat": "gilet",
    "Tailored Waistcoat": "gilet",
    "Skirt": "skirt",
    "Sarong": "skirt",
    "Bra": "bra",
    "Bikini top": "bra",
    "Swimwear top": "bra",
    "Swimwear set": "bra",
    "Underwear set": "bra",
    "Nipple covers": "bra",
    "Bra extender": "bra",
    "Underwear bottom": "briefs",
    "Swimwear bottom": "briefs",
    "Swimsuit": "swimsuit",
    "Bodysuit": "swimsuit",
    "Underwear body": "swimsuit",
    "Underwear corset": "swimsuit",
    "Socks": "socks",
    "Leg warmers": "socks",
    "Sneakers": "sneaker",
    "Other shoe": "sneaker",
    "Ballerinas": "flat",
    "Flat shoe": "flat",
    "Flat shoes": "flat",
    "Slippers": "flat",
    "Moccasins": "flat",
    "Pre-walkers": "flat",
    "Pumps": "heel",
    "Heels": "heel",
    "Wedge": "heel",
    "Sandals": "sandal",
    "Heeled sandals": "sandal",
    "Flip flop": "sandal",
    "Boots": "boots",
    "Bootie": "boots",
    "Bag": "bag",
    "Cross-body bag": "bag",
    "Shoulder bag": "bag",
    "Tote bag": "bag",
    "Backpack": "bag",
    "Weekend/Gym bag": "bag",
    "Bumbag": "bag",
    "Wallet": "bag",
    "Washing bag": "bag",
    "Hat/beanie": "beanie",
    "Beanie": "beanie",
    "Cap/peaked": "cap",
    "Cap": "cap",
    "Hat/brim": "brimhat",
    "Bucket hat": "brimhat",
    "Straw hat": "brimhat",
    "Felt hat": "brimhat",
    "Scarf": "scarf",
    "Tie": "tie",
    "Belt": "belt",
    "Braces": "belt",
    "Earring": "earrings",
    "Earrings": "earrings",
    "Necklace": "earrings",
    "Ring": "earrings",
    "Bracelet": "earrings",
    "Hair clip": "earrings",
    "Watch": "earrings",
    "Hair/alice band": "hairband",
    "Alice band": "hairband",
    "Hairband": "hairband",
    "Headband": "hairband",
    "Hair string": "hairband",
    "Hair ties": "hairband",
    "Sunglasses": "sunglasses",
    "Eyeglasses": "sunglasses",
  };

  const LOOK_BY_APPEARANCE = {
    "Solid": "solid",
    "Unknown": "solid",
    "All over pattern": "allover",
    "Other pattern": "allover",
    "Melange": "melange",
    "Neps": "melange",
    "Slub": "slub",
    "Treatment": "slub",
    "Stripe": "stripe",
    "Denim": "denim",
    "Chambray": "chambray",
    "Check": "check",
    "Argyle": "argyle",
    "Front print": "print",
    "Placement print": "print",
    "Embroidery": "embroidery",
    "Application/3D": "embroidery",
    "Colour blocking": "block",
    "Contrast": "block",
    "Mixed solid/pattern": "block",
    "Lace": "lace",
    "Mesh": "mesh",
    "Transparent": "mesh",
    "Glittering/Metallic": "glitter",
    "Metallic": "glitter",
    "Hologram": "glitter",
    "Sequin": "sequin",
    "Jacquard": "jacquard",
    "Dot": "dot",
    "Other structure": "rib",
  };

  // Sleeve-end cuff lines and armhole seams shared by the long-sleeved tops.
  const LONG_SLEEVE_SEAMS = [
    "M38 24 C40 40 41 56 40 70",
    "M122 24 C120 40 119 56 120 70",
  ];

  function ticks(x0, x1, step, y0, y1) {
    let d = "";
    for (let x = x0; x <= x1 + 0.01; x += step) d += `M${x.toFixed(1)} ${y0}V${y1}`;
    return d;
  }

  /*
    A silhouette is drawn in layers: body (fabric, patterned and lit), parts (extra fabric
    pieces such as lapels and collars), inner (the garment's inside seen through a neckline),
    seams (dashed stitching), lines (solid construction lines), folds (soft drape lines),
    trim (soles and bands in their own colour), straps (stroked fabric), hardware (hooks and
    buckles), dots (buttons). pair draws a shaded twin behind (shoes, socks).
  */
  const SHAPES = {
    tshirt: {
      body: "M60 20 C66 32 94 32 100 20 L124 27 L150 58 L130 74 L118 62 L118 180 L42 180 L42 62 L30 74 L10 58 L36 27 Z",
      inner: "M60 20 C68 24 92 24 100 20 C94 32 66 32 60 20 Z",
      seams: [
        "M57 22 C64 36 96 36 103 22",
        "M12.5 54.9 L32.5 70.9",
        "M147.5 54.9 L127.5 70.9",
        "M42 174 H118",
        "M37 28 C41 40 43 50 42 62",
        "M123 28 C119 40 117 50 118 62",
      ],
      print: [62, 54, 36, 30],
      block: "M0 128 H160 V196 H0 Z",
    },
    sweater: {
      body: "M60 18 C66 30 94 30 100 18 L122 24 C132 28 136 36 138 46 L152 132 L134 137 L120 70 L120 178 L40 178 L40 70 L26 137 L8 132 L22 46 C24 36 28 28 38 24 Z",
      inner: "M60 18 C68 22 92 22 100 18 C94 30 66 30 60 18 Z",
      seams: ["M56 20 C63 36 97 36 104 20", "M40 166 H120", "M9.6 122 L27.6 127", "M150.4 122 L132.4 127", ...LONG_SLEEVE_SEAMS],
      folds: [ticks(44, 116, 6, 167, 177)],
      print: [62, 54, 36, 30],
      block: "M0 0 H160 V60 H0 Z",
    },
    cardigan: {
      body: "M62 16 C70 19 90 19 98 16 L122 24 C132 28 136 36 138 46 L152 132 L134 137 L120 70 L120 178 L40 178 L40 70 L26 137 L8 132 L22 46 C24 36 28 28 38 24 Z",
      inner: "M62 16 L80 62 L98 16 C90 19 70 19 62 16 Z",
      seams: [
        "M57 18 L75.5 66 V178",
        "M103 18 L84.5 66 V178",
        "M40 166 H75",
        "M85 166 H120",
        "M9.6 122 L27.6 127",
        "M150.4 122 L132.4 127",
        "M50 128 H68 V148 H50 Z",
        "M92 128 H110 V148 H92 Z",
        ...LONG_SLEEVE_SEAMS,
      ],
      lines: ["M80 62 V178"],
      dots: [[80, 78], [80, 98], [80, 118], [80, 138], [80, 158]],
      block: "M80 0 H160 V196 H80 Z",
    },
    hoodie: {
      body: "M56 24 C50 10 62 2 80 2 C98 2 110 10 104 24 C96 27 64 27 56 24 Z M60 20 C66 30 94 30 100 20 L122 26 C132 30 136 38 138 48 L152 134 L134 139 L120 72 L120 178 L40 178 L40 72 L26 139 L8 134 L22 48 C24 38 28 30 38 26 Z",
      inner: "M64 21 C66 11 94 11 96 21 C90 33 70 33 64 21 Z",
      seams: [
        "M40 166 H120",
        "M9.6 124 L27.6 129",
        "M150.4 124 L132.4 129",
        "M55 120 L62 101 H98 L105 120 V144 H55 Z",
        "M38 26 C40 42 41 58 40 72",
        "M122 26 C120 42 119 58 120 72",
      ],
      lines: ["M52 122 L60 98 H100 L108 122 V146 H52 Z", "M72 31 L70 56", "M88 31 L90 56"],
      folds: [ticks(44, 116, 6, 167, 177)],
      dots: [[70, 57.5, 1.7], [90, 57.5, 1.7]],
      print: [62, 60, 36, 28],
      block: "M0 0 H160 V64 H0 Z",
    },
    shirt: {
      body: "M62 14 L72 10 H88 L98 14 L122 22 C132 26 136 34 138 44 L152 134 L136 139 L122 72 L122 176 C104 184 92 178 80 182 C68 178 56 184 38 176 L38 72 L24 139 L8 134 L22 44 C24 34 28 26 38 22 Z",
      inner: "M72 10 C76 8 84 8 88 10 L80 24 Z",
      parts: ["M80 24 L72 10 L61 15 L66 36 Z", "M80 24 L88 10 L99 15 L94 36 Z"],
      seams: ["M92 54 H108 V70 C104 73 96 73 92 70 Z", "M38 28 C40 42 40 58 38 72", "M122 28 C120 42 120 58 122 72"],
      lines: ["M77 26 V180", "M83 26 V180", "M9.8 122 L25.8 127", "M150.2 122 L134.2 127"],
      dots: [[80, 38, 1.8], [80, 60, 1.8], [80, 82, 1.8], [80, 104, 1.8], [80, 126, 1.8], [80, 148, 1.8]],
      print: [92, 50, 18, 18],
      block: "M0 0 H80 V196 H0 Z",
    },
    blouse: {
      body: "M64 16 L80 44 L96 16 L118 22 C130 26 138 36 142 50 L150 98 C146 104 136 106 130 102 L120 66 C121 100 124 140 126 176 L34 176 C36 140 39 100 40 66 L30 102 C24 106 14 104 10 98 L18 50 C22 36 30 26 42 22 Z",
      inner: "M64 16 L80 44 L96 16 C90 19 70 19 64 16 Z",
      seams: ["M59 18 L80 52 L101 18", "M12 92 C18 97 26 98 31 95", "M148 92 C142 97 134 98 129 95", "M35 170 H125"],
      folds: ["M16 90 L18 83 M22 93 L23 86 M28 94 L27 87 M144 90 L142 83 M138 93 L137 86 M132 94 L133 87", "M62 60 L56 170", "M98 60 L104 170"],
      print: [64, 70, 32, 26],
      block: "M0 120 H160 V196 H0 Z",
    },
    vesttop: {
      body: "M58 10 H66 C66 32 72 40 80 40 C88 40 94 32 94 10 H102 C102 34 110 46 116 54 L116 180 L44 180 L44 54 C50 46 58 34 58 10 Z",
      inner: "M66 10 C70 22 90 22 94 10 C94 32 88 40 80 40 C72 40 66 32 66 10 Z",
      seams: ["M63 12 C63 36 71 44 80 44 C89 44 97 36 97 12", "M99 12 C99 36 107 48 113 56", "M61 12 C61 36 53 48 47 56", "M44 174 H116"],
      print: [64, 66, 32, 28],
      block: "M0 118 H160 V196 H0 Z",
    },
    dress: {
      body: "M60 12 H68 C68 30 74 36 80 36 C86 36 92 30 92 12 H100 C100 32 106 44 112 52 C110 64 108 74 108 84 L134 180 C112 188 48 188 26 180 L52 84 C52 74 50 64 48 52 C54 44 60 32 60 12 Z",
      inner: "M68 12 C72 20 88 20 92 12 C92 30 86 36 80 36 C74 36 68 30 68 12 Z",
      seams: [
        "M52 84 C70 88 90 88 108 84",
        "M65 14 C65 34 72 40 80 40 C88 40 95 34 95 14",
        "M97 14 C97 34 103 46 108 53",
        "M63 14 C63 34 57 46 52 53",
        "M30 173 C50 180 110 180 130 173",
      ],
      folds: ["M66 92 L54 176", "M80 90 V180", "M94 92 L106 176"],
      print: [66, 48, 28, 24],
      block: "M0 86 H160 V196 H0 Z",
    },
    jumpsuit: {
      body: "M60 12 H68 C68 30 74 36 80 36 C86 36 92 30 92 12 H100 C100 32 106 44 112 52 L112 84 L118 182 H88 L80 112 L72 182 H42 L48 84 L48 52 C54 44 60 32 60 12 Z",
      inner: "M68 12 C72 20 88 20 92 12 C92 30 86 36 80 36 C74 36 68 30 68 12 Z",
      seams: ["M48 84 H112", "M65 14 C65 34 72 40 80 40 C88 40 95 34 95 14", "M43 176 H71.5", "M88.5 176 H117", "M80 88 V110"],
      lines: ["M78 86 L70 100", "M82 86 L92 99"],
      dots: [[80, 85, 2.6]],
      print: [66, 48, 28, 24],
      block: "M0 84 H160 V196 H0 Z",
    },
    dungarees: {
      body: "M48 72 H112 L116 182 H86 L80 110 L74 182 H44 Z M62 40 H98 V72 H62 Z M60 6 H66 L68 42 H62 Z M94 6 H100 L98 42 H92 Z",
      seams: ["M70 50 H90 V64 H70 Z", "M84 72 V96 C84 100 82 102 80 104", "M44.5 175 H74.4", "M85.6 175 H115.5", "M52 72 C58 78 60 86 60 94", "M108 72 C102 78 100 86 100 94"],
      dots: [[65, 44, 2.3], [95, 44, 2.3]],
      block: "M0 72 H160 V196 H0 Z",
    },
    trousers: {
      body: "M48 16 H112 L118 182 H86 L80 66 L74 182 H42 Z",
      parts: ["M56 15 H60 V29 H56 Z", "M100 15 H104 V29 H100 Z"],
      seams: [
        "M48 27 H112",
        "M86 27 V54 C86 60 82 62 80 64",
        "M52 27 C58 32 62 40 62 50",
        "M108 27 C102 32 98 40 98 50",
        "M42.4 175 H74.3",
        "M85.7 175 H117.6",
      ],
      folds: ["M61 32 L58 176", "M99 32 L102 176"],
      dots: [[80, 21.5, 2]],
      block: "M80 0 H160 V196 H80 Z",
    },
    leggings: {
      body: "M50 16 H110 C110 40 106 60 104 90 L98 186 H86 L80 70 L74 186 H62 L56 90 C54 60 50 40 50 16 Z",
      seams: ["M50 30 H110", "M80 30 V66", "M62.3 180 H73.7", "M86.3 180 H97.7"],
      folds: ["M64 40 L66 150", "M96 40 L94 150"],
      block: "M0 100 H160 V196 H0 Z",
    },
    shorts: {
      body: "M44 26 H116 L126 112 L88 120 L80 74 L72 120 L34 112 Z",
      parts: ["M52 25 H56 V39 H52 Z", "M104 25 H108 V39 H104 Z"],
      seams: [
        "M44 37 H116",
        "M86 37 V62 C86 68 82 70 80 72",
        "M48 37 C54 42 58 50 58 60",
        "M112 37 C106 42 102 50 102 60",
        "M35 106.5 L72.6 114.5",
        "M125 106.5 L87.4 114.5",
      ],
      dots: [[80, 31.5, 2]],
      block: "M80 0 H160 V196 H80 Z",
    },
    skirt: {
      body: "M54 22 H106 L130 176 C104 184 56 184 30 176 Z",
      seams: ["M52.3 33 H107.7", "M31.5 169 C56 177 104 177 128.5 169"],
      folds: ["M66 34 L56 178", "M80 34 V181", "M94 34 L104 178"],
      dots: [[100, 27.5, 1.8]],
      print: [64, 90, 32, 26],
      block: "M0 110 H160 V196 H0 Z",
    },
    jacket: {
      body: "M64 14 C70 18 90 18 96 14 L122 22 C132 26 136 34 138 44 L152 140 L134 145 L122 74 L122 178 L38 178 L38 74 L26 145 L8 140 L22 44 C24 34 28 26 38 22 Z",
      inner: "M64 14 C70 18 90 18 96 14 L80 82 Z",
      innerFill: "shirting",
      parts: [
        "M64 14 L55 20 L59 32 L55.5 35 L67 57 L80 82 Z",
        "M96 14 L105 20 L101 32 L104.5 35 L93 57 L80 82 Z",
        "M44 128 H68 V136 H44 Z",
        "M92 128 H116 V136 H92 Z",
      ],
      seams: ["M38 22 C40 40 40 56 38 74", "M122 22 C120 40 120 56 122 74"],
      lines: ["M80 82 V178", "M59 32 L65.5 30.5", "M101 32 L94.5 30.5", "M94 68 H110", "M9.4 130 L27.4 135", "M150.6 130 L132.6 135"],
      dots: [[80, 100, 2.4], [80, 124, 2.4]],
      block: "M0 0 H80 V196 H0 Z",
    },
    coat: {
      body: "M62 12 C70 16 90 16 98 12 L124 20 C134 24 138 32 140 42 L154 150 L136 155 L124 76 L130 190 L30 190 L36 76 L24 155 L6 150 L20 42 C22 32 26 24 36 20 Z",
      inner: "M62 12 C70 16 90 16 98 12 L80 60 Z",
      innerFill: "shirting",
      parts: [
        "M62 12 L51 19 L56 33 L51.5 36 L66 52 L80 60 Z",
        "M98 12 L109 19 L104 33 L108.5 36 L94 52 L80 60 Z",
        "M34.7 100 H125.3 L125.9 110 H34.1 Z",
      ],
      lines: ["M80 60 L94 74 L96 100 M96 110 L97 190", "M42 132 L54 126", "M118 132 L106 126", "M7.5 140 L25.4 145", "M152.5 140 L134.6 145"],
      hardware: [["M74 98 H86 V112 H74 Z", 1.6]],
      dots: [[70, 84, 2.4], [90, 84, 2.4], [70, 124, 2.4], [90, 124, 2.4]],
      block: "M0 0 H80 V196 H0 Z",
    },
    gilet: {
      body: "M62 14 C70 18 90 18 98 14 L114 22 C116 40 120 56 124 66 L124 178 L36 178 L36 66 C40 56 44 40 46 22 Z",
      inner: "M62 14 C70 18 90 18 98 14 L80 60 Z",
      seams: ["M36 84 H124", "M36 104 H124", "M36 124 H124", "M36 144 H124", "M36 164 H124", "M66 52 L48 30", "M94 52 L112 30"],
      lines: ["M80 60 V178"],
      block: "M0 0 H160 V84 H0 Z",
    },
    bra: {
      body: "M30 106 C30 80 46 62 70 64 C76 76 79 92 80 108 C64 116 44 116 30 106 Z M130 106 C130 80 114 62 90 64 C84 76 81 92 80 108 C96 116 116 116 130 106 Z M18 104 C40 116 120 116 142 104 L142 118 C120 128 40 128 18 118 Z M44 70 L58 18 L62 19 L49 70 Z M116 70 L102 18 L98 19 L111 70 Z",
      seams: ["M38 92 C50 80 64 76 76 80", "M122 92 C110 80 96 76 84 80", "M20 111 C40 122 120 122 140 111"],
      hardware: [["M51.5 42 L56.5 43.5", 2.4], ["M108.5 42 L103.5 43.5", 2.4]],
      dots: [[80, 109, 2.2]],
      block: "M0 100 H160 V196 H0 Z",
    },
    briefs: {
      body: "M26 62 C60 70 100 70 134 62 C130 86 112 100 100 112 C92 120 90 132 90 146 H70 C70 132 68 120 60 112 C48 100 30 86 26 62 Z",
      seams: ["M27 70 C60 78 100 78 133 70", "M128 74 C122 90 108 102 98 112", "M32 74 C38 90 52 102 62 112"],
      lines: ["M70 128 C76 126 84 126 90 128"],
      block: "M0 0 H160 V76 H0 Z",
    },
    swimsuit: {
      body: "M58 12 H66 C66 34 72 44 80 44 C88 44 94 34 94 12 H102 C102 36 108 50 114 60 C110 90 110 110 114 128 C104 132 94 142 90 162 H70 C66 142 56 132 46 128 C50 110 50 90 46 60 C52 50 58 36 58 12 Z",
      inner: "M66 12 C70 24 90 24 94 12 C94 34 88 44 80 44 C72 44 66 34 66 12 Z",
      seams: ["M63 14 C63 38 71 48 80 48 C89 48 97 38 97 14", "M112 122 C102 128 92 138 88 156", "M48 122 C58 128 68 138 72 156"],
      print: [66, 70, 28, 26],
      block: "M0 96 H160 V196 H0 Z",
    },
    socks: {
      body: "M52 16 H88 V104 C88 114 92 120 100 124 L130 140 C142 146 146 160 138 170 C130 180 118 180 108 174 L66 150 C56 144 52 132 52 120 Z",
      pair: [-18, 8],
      trim: [
        ["M52 118 C52 132 56 144 66 150 L72 140 C64 136 60 128 60 118 Z", "shade"],
        ["M124 137 L130 140 C142 146 146 160 138 170 C130 180 118 180 108 174 L114 165 C122 169 130 167 133 161 C137 153 131 145 120 143 Z", "shade"],
      ],
      seams: ["M52 30 H88"],
      folds: [ticks(55, 85, 4, 17, 29)],
      block: "M0 0 H160 V60 H0 Z",
    },
    sneaker: {
      body: "M20 132 L20 100 C20 92 24 88 30 88 C38 88 44 96 54 96 C60 96 62 84 70 80 L76 78 C80 77 84 78 88 81 L118 102 C134 108 144 114 145 124 L145 132 Z",
      pair: [-12, -26],
      trim: [["M16 132 H148 C150 140 146 146 138 146 H24 C16 146 13 140 16 132 Z", "sole"]],
      seams: ["M36 132 C44 116 66 108 92 110 C108 112 118 120 122 132", "M24 97 C32 93 42 99 52 100"],
      lines: ["M126 106 C128 116 128 124 126 132", "M87 85 L92 91 M95 90.6 L100 96.6 M103 96.2 L108 102.2 M111 101.8 L116 107.8"],
      dots: [[89, 88, 1.3], [97, 93.6, 1.3], [105, 99.2, 1.3], [113, 104.8, 1.3]],
      block: "M0 112 H160 V196 H0 Z",
    },
    flat: {
      body: "M54 26 C68 26 76 50 76 84 C76 120 72 150 68 168 C66 178 60 184 52 184 C44 184 38 178 36 168 C32 150 30 120 30 84 C30 50 40 26 54 26 Z M106 26 C120 26 130 50 130 84 C130 120 128 150 124 168 C122 178 116 184 108 184 C100 184 94 178 92 168 C88 150 84 120 84 84 C84 50 92 26 106 26 Z",
      inner: "M53 98 C64 98 68 120 68 144 C68 164 62 176 53 176 C44 176 38 164 38 144 C38 120 42 98 53 98 Z M107 98 C116 98 122 120 122 144 C122 164 116 176 107 176 C98 176 92 164 92 144 C92 120 96 98 107 98 Z",
      seams: ["M53 94 C66 94 72 120 72 144", "M107 94 C120 94 126 120 126 144"],
      lines: ["M47 92 L59 98 M59 92 L47 98", "M101 92 L113 98 M113 92 L101 98"],
      dots: [[53, 95, 2], [107, 95, 2]],
      block: "M0 0 H160 V90 H0 Z",
    },
    heel: {
      body: "M22 92 C34 92 44 100 56 112 C70 124 98 124 120 124 C136 124 146 128 146 136 C146 140 142 142 136 142 H72 C60 142 50 136 40 128 L32 122 C26 116 22 104 22 92 Z",
      pair: [-4, -40],
      inner: "M26 94 C36 96 46 104 56 114 C66 120 78 120 86 118 C72 114 60 104 50 98 C42 94 32 92 26 94 Z",
      trim: [["M24 108 L34 122 L33 164 H28 Z", "deep"]],
      seams: ["M58 118 C70 128 98 128 122 128"],
      block: "M96 0 H160 V196 H96 Z",
    },
    sandal: {
      body: "M54 26 C68 26 76 46 76 80 C76 116 72 148 68 168 C66 178 60 182 52 182 C44 182 38 178 36 168 C32 148 30 116 30 80 C30 46 40 26 54 26 Z M106 26 C120 26 130 46 130 80 C130 116 128 148 124 168 C122 178 116 182 108 182 C100 182 94 178 92 168 C88 148 84 116 84 80 C84 46 92 26 106 26 Z",
      bodyFill: "shade",
      straps: [
        ["M32 74 C44 66 62 66 75 74", 8],
        ["M86 74 C98 66 116 66 129 74", 8],
        ["M34 142 C44 136 60 136 71 142", 5],
        ["M89 142 C100 136 116 136 126 142", 5],
      ],
      seams: ["M54 31 C65 31 71 48 71 80 C71 114 67 146 64 166", "M106 31 C117 31 125 48 125 80 C125 114 123 146 120 166"],
      hardware: [["M68 138 H73 V144 H68 Z", 1.2], ["M122 138 H127 V144 H122 Z", 1.2]],
    },
    boots: {
      body: "M50 20 H92 L94 112 C96 122 104 128 122 132 C138 136 146 144 146 154 V160 H46 C46 140 48 120 48 100 Z",
      trim: [["M44 158 H148 V166 H44 Z", "deep"], ["M46 166 H66 L65 180 H47 Z", "deep"]],
      seams: ["M50 30 H92", "M50 100 C64 98 82 100 94 112", "M96 118 C108 128 128 132 140 140"],
      lines: ["M56 30 V150"],
      hardware: [["M56 30 L52 38", 2]],
      block: "M0 0 H160 V100 H0 Z",
    },
    bag: {
      body: "M26 78 H134 L142 178 H18 Z",
      straps: [["M52 78 C52 34 108 34 108 78", 6]],
      seams: ["M25 88 H135", "M19.5 168 H140.5"],
      dots: [[52, 84, 1.8], [108, 84, 1.8]],
      print: [58, 108, 44, 34],
      block: "M0 128 H160 V196 H0 Z",
    },
    beanie: {
      body: "M34 124 C32 70 52 48 80 48 C108 48 128 70 126 124 Z M80 8 C88 8 94 14 94 22 C94 30 88 36 80 36 C72 36 66 30 66 22 C66 14 72 8 80 8 Z",
      parts: ["M30 120 H130 V156 H30 Z"],
      folds: [ticks(35, 125, 5, 122, 154), "M58 120 C56 90 64 62 80 50", "M102 120 C104 90 96 62 80 50"],
      block: "M0 120 H160 V196 H0 Z",
    },
    cap: {
      body: "M28 118 C26 76 50 54 80 54 C110 54 134 76 132 118 Z",
      parts: ["M28 118 C60 126 132 124 152 132 C150 142 128 146 100 142 C70 138 42 134 28 128 Z"],
      seams: ["M80 54 C70 70 66 96 66 120", "M80 54 C90 70 94 96 94 120", "M34 128 C66 134 124 136 146 136"],
      dots: [[80, 55, 3], [60, 84, 1.3], [100, 84, 1.3]],
      block: "M0 120 H160 V196 H0 Z",
    },
    brimhat: {
      body: "M14 118 C14 104 46 96 80 96 C114 96 146 104 146 118 C146 132 114 140 80 140 C46 140 14 132 14 118 Z M46 112 C46 76 58 56 80 56 C102 56 114 76 114 112 Z",
      trim: [["M46 98 C60 104 100 104 114 98 L114 110 C100 116 60 116 46 110 Z", "deep"]],
      seams: ["M20 120 C30 128 54 134 80 134 C106 134 130 128 140 120"],
      block: "M0 0 H160 V100 H0 Z",
    },
    scarf: {
      body: "M46 14 H116 L112 44 H50 Z M50 40 H80 L84 172 H54 Z M84 40 H112 L118 160 H90 Z",
      folds: ["M66 44 L68 168", "M100 44 L104 158", "M60 22 L102 36"],
      lines: [ticks(56, 82, 3, 172, 181), ticks(92, 116, 3, 160, 169)],
      block: "M0 0 H160 V44 H0 Z",
    },
    tie: {
      body: "M74 16 H86 L90 30 L84 34 L96 150 L80 172 L64 150 L76 34 L70 30 Z",
      lines: ["M76 34 H84"],
      seams: ["M67 148 L80 166 L93 148"],
      block: "M0 100 H160 V196 H0 Z",
    },
    belt: {
      body: "M14 124 L128 58 L138 74 L24 140 Z",
      seams: ["M18 127 L129 63", "M22 136 L134 71"],
      hardware: [["M116 58 L136 46 L148 66 L128 78 Z", 2.4], ["M120 64 L140 53", 2]],
      dots: [[50, 109, 1.6], [62, 102, 1.6], [74, 95, 1.6], [86, 88, 1.6]],
    },
    earrings: {
      body: "M60 54 C72 72 72 98 60 114 C48 98 48 72 60 54 Z M104 54 C116 72 116 98 104 114 C92 98 92 72 104 54 Z",
      hardware: [
        ["M60 48 C58 30 74 28 74 44", 2],
        ["M104 48 C102 30 118 28 118 44", 2],
        ["M60 48 C62 48 63 49 63 51 C63 53 62 54 60 54 C58 54 57 53 57 51 C57 49 58 48 60 48 Z", 1.4],
        ["M104 48 C106 48 107 49 107 51 C107 53 106 54 104 54 C102 54 101 53 101 51 C101 49 102 48 104 48 Z", 1.4],
      ],
    },
    hairband: {
      body: "M24 128 C24 44 136 44 136 128 L126 128 C126 58 34 58 34 128 Z",
      seams: ["M29 126 C29 52 131 52 131 126"],
    },
    sunglasses: {
      body: "M20 90 C20 80 30 76 46 76 C64 76 72 80 72 92 C72 108 62 116 46 116 C30 116 20 106 20 90 Z M88 92 C88 80 96 76 114 76 C130 76 140 80 140 90 C140 106 130 116 114 116 C98 116 88 108 88 92 Z",
      hardware: [["M72 88 C76 82 84 82 88 88", 3], ["M20 86 L8 80", 3], ["M140 86 L152 80", 3]],
      folds: ["M30 86 C34 82 40 81 46 82", "M98 86 C102 82 108 81 114 82"],
    },
    hanger: {
      body: "M32 56 H128 L122 180 H38 Z",
      inner: "M64 56 C70 68 90 68 96 56 Z",
      seams: ["M38.5 172 H121.5"],
      hardware: [["M80 28 C80 20 90 18 90 12 C90 6 84 3 79 6", 2.2], ["M80 28 L28 56 H132 Z", 2.4]],
      block: "M0 120 H160 V196 H0 Z",
    },
  };

  function rgb(hex) {
    const n = parseInt(hex.slice(1), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function mix(hex, other, t) {
    const a = rgb(hex);
    const b = rgb(other);
    return (
      "#" +
      a
        .map((v, i) => Math.round(v + (b[i] - v) * t).toString(16).padStart(2, "0"))
        .join("")
    );
  }

  function luminance(hex) {
    const [r, g, b] = rgb(hex).map((v) => {
      const c = v / 255;
      return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }

  function colourHex(name) {
    return FABRIC[name] || FABRIC.Unknown;
  }

  function palette(colourName, look) {
    const fabric = colourHex(colourName);
    const dark = luminance(fabric) < 0.2;
    const stitch =
      look === "denim" || look === "chambray"
        ? DENIM_TOPSTITCH
        : STITCH[colourName] || (dark ? mix(fabric, "#FFFFFF", 0.24) : mix(fabric, "#000000", 0.26));
    return {
      fabric,
      dark,
      stitch,
      edge: dark ? mix(fabric, "#000000", 0.5) : mix(fabric, "#111111", 0.44),
      shade: mix(fabric, "#000000", dark ? 0.32 : 0.16),
      deep: dark ? "#0E0E0F" : mix(fabric, "#1B1B1D", 0.72),
      contrast: dark ? mix(fabric, "#FFFFFF", 0.7) : mix(fabric, "#111111", 0.66),
      sole: luminance(fabric) > 0.75 ? "#E2E0D9" : "#EFEDE7",
      block: luminance(fabric) > 0.45 ? mix(fabric, "#1B1B1D", 0.78) : mix(fabric, "#F3EFE6", 0.74),
    };
  }

  function patternDefs(look, id, c) {
    const open = (w, h, extra) =>
      `<pattern id="${id}" width="${w}" height="${h}" patternUnits="userSpaceOnUse"${extra || ""}>`;
    const lighter = mix(c.fabric, "#FFFFFF", 0.45);
    const darker = mix(c.fabric, "#000000", 0.35);
    switch (look) {
      case "stripe":
        return `${open(160, 10)}<rect y="1" width="160" height="3.4" fill="${c.contrast}" opacity=".9"/><rect y="6.6" width="160" height=".8" fill="${c.contrast}" opacity=".5"/></pattern>`;
      case "check":
        return `${open(14, 14)}<rect width="7" height="14" fill="${c.contrast}" opacity=".26"/><rect width="14" height="7" fill="${c.contrast}" opacity=".26"/><path d="M0 10.5H14M10.5 0V14" stroke="${c.contrast}" stroke-width=".6" opacity=".55"/></pattern>`;
      case "argyle":
        return `${open(20, 28)}<path d="M10 0L20 14L10 28L0 14Z" fill="${c.contrast}" opacity=".24"/><path d="M0 0L20 28M20 0L0 28" stroke="${c.contrast}" stroke-width=".6" opacity=".5"/></pattern>`;
      case "denim":
      case "chambray":
        return `${open(3, 3, ' patternTransform="rotate(-38)"')}<rect width="3" height="1.1" fill="${look === "denim" ? lighter : "#FFFFFF"}" opacity="${look === "denim" ? 0.22 : 0.3}"/></pattern>`;
      case "melange":
      case "slub":
        return `${open(9, 9)}<g fill="${lighter}" opacity=".55"><rect x="1" y="1.5" width="1.6" height=".9"/><rect x="5.5" y="4" width="2.2" height=".8"/><rect x="2.5" y="7" width="1.4" height=".8"/></g><g fill="${darker}" opacity=".35"><rect x="6.5" y="0.5" width="1.4" height=".8"/><rect x="0.4" y="4.6" width="2" height=".8"/><rect x="4.4" y="7.6" width="1.8" height=".8"/></g>${look === "slub" ? `<rect x="0" y="2.8" width="9" height=".5" fill="${lighter}" opacity=".35"/>` : ""}</pattern>`;
      case "rib":
        return `${open(4, 10)}<rect width="1.3" height="10" fill="${darker}" opacity=".22"/></pattern>`;
      case "allover":
        return `${open(18, 18)}<g fill="${c.contrast}" opacity=".7"><circle cx="4.5" cy="2.6" r="1.3"/><circle cx="4.5" cy="6.4" r="1.3"/><circle cx="2.6" cy="4.5" r="1.3"/><circle cx="6.4" cy="4.5" r="1.3"/></g><circle cx="4.5" cy="4.5" r=".9" fill="${c.fabric}"/><ellipse cx="13.5" cy="13.5" rx="2.6" ry="1.1" transform="rotate(-35 13.5 13.5)" fill="${c.contrast}" opacity=".5"/></pattern>`;
      case "jacquard":
        return `${open(12, 12)}<path d="M6 0L12 6L6 12L0 6Z" fill="none" stroke="${c.contrast}" stroke-width=".7" opacity=".45"/><circle cx="6" cy="6" r="1.2" fill="${c.contrast}" opacity=".4"/></pattern>`;
      case "lace":
        return `${open(10, 10)}<circle cx="5" cy="5" r="3.8" fill="none" stroke="${c.contrast}" stroke-width=".6" opacity=".6"/><circle cx="0" cy="0" r="1.8" fill="none" stroke="${c.contrast}" stroke-width=".5" opacity=".5"/><circle cx="10" cy="10" r="1.8" fill="none" stroke="${c.contrast}" stroke-width=".5" opacity=".5"/><circle cx="5" cy="5" r=".8" fill="${c.contrast}" opacity=".5"/></pattern>`;
      case "mesh":
        return `${open(5, 5)}<path d="M0 0H5V5" fill="none" stroke="${c.contrast}" stroke-width=".45" opacity=".45"/></pattern>`;
      case "dot":
        return `${open(12, 12)}<circle cx="3" cy="3" r="1.8" fill="${c.contrast}" opacity=".85"/><circle cx="9" cy="9" r="1.8" fill="${c.contrast}" opacity=".85"/></pattern>`;
      case "glitter":
        return `${open(14, 14)}<path d="M3 1.5L3.6 3L5 3.5L3.6 4L3 5.5L2.4 4L1 3.5L2.4 3Z" fill="#FFFFFF" opacity=".75"/><circle cx="10" cy="9" r=".7" fill="#FFFFFF" opacity=".7"/><circle cx="7" cy="12" r=".45" fill="#FFFFFF" opacity=".6"/></pattern>`;
      case "sequin":
        return `${open(6, 5)}<circle cx="3" cy="2.5" r="2.4" fill="none" stroke="${lighter}" stroke-width=".5" opacity=".7"/><circle cx="2.2" cy="1.8" r=".6" fill="#FFFFFF" opacity=".55"/></pattern>`;
      default:
        return "";
    }
  }

  function printMark(look, box, c) {
    const [x, y, w, h] = box;
    if (look === "embroidery") {
      const cx = x + w / 2;
      const cy = y + h / 2;
      const r = Math.min(w, h) * 0.18;
      let petals = "";
      for (let i = 0; i < 5; i += 1) {
        const a = (i / 5) * Math.PI * 2 - Math.PI / 2;
        petals += `<ellipse cx="${(cx + Math.cos(a) * r * 1.4).toFixed(2)}" cy="${(cy + Math.sin(a) * r * 1.4).toFixed(2)}" rx="${(r * 0.9).toFixed(2)}" ry="${(r * 0.55).toFixed(2)}" transform="rotate(${((a * 180) / Math.PI).toFixed(1)} ${(cx + Math.cos(a) * r * 1.4).toFixed(2)} ${(cy + Math.sin(a) * r * 1.4).toFixed(2)})"/>`;
      }
      return `<g fill="none" stroke="${c.contrast}" stroke-width=".9" stroke-dasharray="1.6 1" opacity=".9">${petals}</g><circle cx="${cx}" cy="${cy}" r="${(r * 0.6).toFixed(2)}" fill="${c.contrast}" opacity=".9"/>`;
    }
    const sunR = h * 0.17;
    const wave = (yy) =>
      `M${x + 3} ${yy} C${x + w * 0.25} ${yy - 4} ${x + w * 0.4} ${yy + 4} ${x + w / 2} ${yy} S${x + w * 0.8} ${yy - 4} ${x + w - 3} ${yy}`;
    return (
      `<g fill="none" stroke="${c.contrast}" stroke-linecap="round">` +
      `<rect x="${x}" y="${y}" width="${w}" height="${h}" stroke-width="1.1"/>` +
      `<path d="${wave(y + h * 0.66)}" stroke-width="1.4"/>` +
      `<path d="${wave(y + h * 0.84)}" stroke-width="1"/>` +
      `</g><circle cx="${(x + w * 0.68).toFixed(2)}" cy="${(y + h * 0.34).toFixed(2)}" r="${sunR.toFixed(2)}" fill="${c.contrast}"/>`
    );
  }

  function paths(list, attrs) {
    return (list || []).map((d) => `<path d="${d}"${attrs}/>`).join("");
  }

  function shapeFor(article) {
    return SHAPES[SHAPE_BY_TYPE[article.product_type_name]] ? SHAPE_BY_TYPE[article.product_type_name] : "hanger";
  }

  function render(article, uid) {
    const kind = shapeFor(article);
    const shape = SHAPES[kind];
    const look = LOOK_BY_APPEARANCE[article.graphical_appearance_name] || "solid";
    const c = palette(article.colour_group_name, look);
    const id = `nwb${uid}`;
    const bodyFill = shape.bodyFill ? c[shape.bodyFill] : c.fabric;
    const translucent = article.colour_group_name === "Transparent" ? ' fill-opacity=".72"' : "";
    const pattern = patternDefs(look, `${id}p`, c);
    const edge = ` fill="none" stroke="${c.edge}" stroke-width="1" stroke-linejoin="round" vector-effect="non-scaling-stroke"`;
    const pieces = [shape.body, ...(shape.parts || [])];

    let svg =
      `<svg class="garment" viewBox="0 0 160 196" xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false" data-shape="${kind}">` +
      `<defs>${pattern}` +
      `<linearGradient id="${id}l" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFFFFF" stop-opacity=".2"/><stop offset=".55" stop-color="#FFFFFF" stop-opacity="0"/><stop offset="1" stop-color="#000000" stop-opacity=".12"/></linearGradient>` +
      `<clipPath id="${id}c">${pieces.map((d) => `<path d="${d}"/>`).join("")}</clipPath>` +
      `</defs>`;

    if (shape.pair) {
      const [dx, dy] = shape.pair;
      const twin = [shape.body, ...(shape.trim || []).map(([d]) => d)];
      svg += `<g transform="translate(${dx} ${dy})">${paths(twin, ` fill="${c.shade}"`)}${paths(twin, edge)}</g>`;
    }

    svg += `<g transform="translate(2.4 3.2)" opacity=".09">${paths(pieces, ' fill="#000000"')}</g>`;
    svg += paths(pieces, ` fill="${bodyFill}"${translucent}`);
    if (look === "block" && shape.block) {
      svg += `<path d="${shape.block}" fill="${c.block}" clip-path="url(#${id}c)"/>`;
    }
    if (pattern) svg += `<rect width="160" height="196" fill="url(#${id}p)" clip-path="url(#${id}c)"/>`;
    if (look === "glitter") {
      svg += `<path d="M-20 150L120 -10H150L10 150ZM40 196L196 30V60L70 196Z" fill="#FFFFFF" opacity=".16" clip-path="url(#${id}c)"/>`;
    }
    svg += `<rect width="160" height="196" fill="url(#${id}l)" clip-path="url(#${id}c)"/>`;
    svg += paths(pieces, edge);

    (shape.trim || []).forEach(([d, tone]) => {
      svg += `<path d="${d}" fill="${c[tone]}"/><path d="${d}"${edge}/>`;
    });
    if (shape.inner) {
      const fill = shape.innerFill === "shirting" ? SHIRTING : c.shade;
      svg += `<path d="${shape.inner}" fill="${fill}"/><path d="${shape.inner}"${edge}/>`;
    }
    (shape.straps || []).forEach(([d, width]) => {
      svg += `<path d="${d}" fill="none" stroke="${c.edge}" stroke-width="${width + 1.6}" stroke-linecap="round"/><path d="${d}" fill="none" stroke="${c.fabric}" stroke-width="${width}" stroke-linecap="round"/>`;
    });
    if ((look === "print" || look === "embroidery") && shape.print) {
      svg += printMark(look, shape.print, c);
    }
    svg += paths(shape.folds, ` fill="none" stroke="${c.stitch}" stroke-width=".8" opacity=".55" stroke-linecap="round"`);
    svg += paths(shape.seams, ` fill="none" stroke="${c.stitch}" stroke-width=".9" stroke-dasharray="2.4 1.8" stroke-linecap="round"`);
    svg += paths(shape.lines, ` fill="none" stroke="${c.edge}" stroke-width=".9" opacity=".85" stroke-linecap="round"`);
    (shape.hardware || []).forEach(([d, width]) => {
      svg += `<path d="${d}" fill="none" stroke="${HARDWARE}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`;
    });
    (shape.dots || []).forEach(([x, y, r]) => {
      const radius = r || 2.2;
      svg += `<circle cx="${x}" cy="${y}" r="${radius}" fill="${c.dark ? c.contrast : c.edge}" opacity=".9"/><circle cx="${x - radius * 0.3}" cy="${y - radius * 0.3}" r="${radius * 0.32}" fill="#FFFFFF" opacity=".5"/>`;
    });
    return svg + "</svg>";
  }

  root.NWBGarments = {
    render,
    colourHex,
    shapeFor,
    shapes: Object.keys(SHAPES),
    colours: Object.keys(FABRIC),
  };
})(typeof window !== "undefined" ? window : globalThis);
