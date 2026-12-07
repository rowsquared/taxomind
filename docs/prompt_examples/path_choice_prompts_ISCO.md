# Path-choice prompts for one ISCO query

Rendered from the code and config for one query (same 30 retrieved paths in each section). Each section is what Haiku received.

- Section 1 is the `haiku_paths_domain_rules` run (current best).
- Section 2 is the `haiku_rich` run, which had no coding rules.
- Section 3 is the `haiku_paths_not_notes` run.

The 'Coding conventions' block in sections 1 and 3 was added by hand: those runs had it, but the config currently in the working tree no longer does.

## 1_plain_with_domain_rules (current default)

### System

```text
You classify records into the hierarchical taxonomy ISCO-08 (International Standard Classification of Occupations), according to the occupation of the person described, i.e. the job they do. You get the record's fields and a numbered list of candidate paths, each going from the broadest level (level 1) down to the most specific one. Choose the path that fits the record best. Then choose the deepest level of that path that the record's information supports: stop at a broader level when the fields do not say enough to tell the more specific categories apart, and never guess a more specific level. Give your confidence, from 0 (guess) to 1 (certain), that the category at the chosen level is correct. When category notes are given, use them: the example records show what belongs in a category, and the records after "not:" belong to the category named in brackets instead.

Coding conventions:
- Agriculture and fishing: code only major group 6 unless both the crop or animal type and whether production is market-oriented (61x/62x) or subsistence (63x) are stated.
- Bananas and other fruit trees are tree and shrub crops (6112), not field crops (6111).
```

### User

```text
Record:
Job description: cooking and selling food
Industry / workplace: restaurant

Candidate paths (level number in brackets, broadest first):
1. [1] Service and Sales Workers > [2] Sales Workers > [3] Street and Market Salespersons > [4] Street Food Salespersons
2. [1] Service and Sales Workers > [2] Personal Service Workers > [3] Cooks > [4] Cooks
3. [1] Service and Sales Workers > [2] Sales Workers > [3] Other Sales Workers > [4] Food Service Counter Attendants
4. [1] Elementary Occupations > [2] Food Preparation Assistants > [3] Food Preparation Assistants > [4] Fast Food Preparers
5. [1] Managers > [2] Hospitality, Retail and Other Services Managers > [3] Hotel and Restaurant Managers > [4] Restaurant Managers
6. [1] Technicians and Associate Professionals > [2] Legal, Social, Cultural and Related Associate Professionals > [3] Artistic, Cultural and Culinary Associate Professionals > [4] Chefs
7. [1] Service and Sales Workers > [2] Sales Workers > [3] Street and Market Salespersons > [4] Stall and Market Salespersons
8. [1] Elementary Occupations > [2] Street and Related Sales and Service Workers > [3] Street Vendors (excluding Food) > [4] Street Vendors (excluding Food)
9. [1] Plant and Machine Operators, and Assemblers > [2] Stationary Plant and Machine Operators > [3] Food and Related Products Machine Operators > [4] Food and Related Products Machine Operators
10. [1] Professionals > [2] Business and Administration Professionals > [3] Sales, Marketing and Public Relations Professionals > [4] Information and Communications Technology Sales Professionals
11. [1] Elementary Occupations > [2] Food Preparation Assistants > [3] Food Preparation Assistants > [4] Kitchen Helpers
12. [1] Professionals > [2] Business and Administration Professionals > [3] Sales, Marketing and Public Relations Professionals > [4] Technical and Medical Sales Professionals (excluding ICT)
13. [1] Service and Sales Workers > [2] Sales Workers > [3] Shop Aalespersons > [4] Shop Sales Assistants
14. [1] Service and Sales Workers > [2] Personal Service Workers > [3] Waiters and Bartenders > [4] Waiters
15. [1] Technicians and Associate Professionals > [2] Business and Administration Associate Professionals > [3] Sales and Purchasing Agents and Brokers > [4] Commercial Sales Representatives
16. [1] Service and Sales Workers > [2] Sales Workers > [3] Other Sales Workers > [4] Door-to-door Salespersons
17. [1] Craft and Related Trades Workers > [2] Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers > [3] Food Processing and Related Trades Workers > [4] Butchers, Fishmongers and Related Food Preparers
18. [1] Managers > [2] Administrative and Commercial Managers > [3] Sales, Marketing and Development Managers > [4] Sales and Marketing Managers
19. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-oriented Skilled Agricultural Workers > [3] Mixed Crop and Animal Producers > [4] Mixed Crop and Animal Producers
20. [1] Managers > [2] Hospitality, Retail and Other Services Managers > [3] Retail and Wholesale Trade Managers > [4] Retail and Wholesale Trade Managers
21. [1] Craft and Related Trades Workers > [2] Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers > [3] Food Processing and Related Trades Workers > [4] Bakers, Pastry-cooks and Confectionery Makers
22. [1] Service and Sales Workers > [2] Personal Service Workers > [3] Waiters and Bartenders > [4] Bartenders
23. [1] Service and Sales Workers > [2] Sales Workers > [3] Shop Aalespersons > [4] Shopkeepers
24. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-oriented Skilled Agricultural Workers > [3] Animal Producers > [4] Poultry Producers
25. [1] Technicians and Associate Professionals > [2] Business and Administration Associate Professionals > [3] Business Services Agents > [4] Real Estate Agents and Property Managers
26. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-oriented Skilled Agricultural Workers > [3] Market Gardeners and Crop Growers > [4] Field Crop and Vegetable Growers
27. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-Oriented Skilled Forestry, Fishery and Hunting Workers > [3] Fishery Workers, Hunters and Trappers > [4] Aquaculture Workers
28. [1] Professionals > [2] Health Professionals > [3] Other Health Professionals > [4] Dieticians and Nutritionists
29. [1] Craft and Related Trades Workers > [2] Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers > [3] Food Processing and Related Trades Workers > [4] Food and Beverage Tasters and Graders
30. [1] Technicians and Associate Professionals > [2] Business and Administration Associate Professionals > [3] Business Services Agents > [4] Business Services Agents Not Elsewhere Classified

Category definitions:
- Service and Sales Workers: Workers who provide personal and protective services related to travel, housekeeping, catering, personal care, security, or sell goods in shops, marke
- Sales Workers: Sales workers sell and demonstrate goods in wholesale or retail settings, including shops, markets, door-to-door, telephone, or customer contact centr
- Street and Market Salespersons: Sell goods and prepare or sell ready-to-eat food and drinks from stalls in markets or streets.
- Street Food Salespersons: Prepare and sell hot or cold foods and beverages ready for immediate consumption in streets and public places.
- Personal Service Workers: Workers who provide personal services related to travel, housekeeping, catering, hospitality, hairdressing, beauty treatment, animal care, companionsh
- Cooks: Cooks plan, prepare, and cook meals according to recipes or supervision in various settings such as restaurants, hotels, and private households.
- Cooks: Cooks plan, prepare, and cook meals according to recipes or under supervision in various settings such as restaurants, hotels, and private households.
- Other Sales Workers: Sales workers who display, demonstrate, and sell goods, food, and services to the public outside of markets, streets, and shops.
- Food Service Counter Attendants: Serve customers at food counters and prepare simple food items in various food service settings.
- Elementary Occupations: Elementary occupations involve simple, routine tasks often requiring hand-held tools and physical effort, needing basic skills.
- Food Preparation Assistants: Prepare and cook simple or pre-cooked foods and beverages, clean kitchen and dining areas, and wash dishes.
- Food Preparation Assistants: Prepare and cook small variety of pre-cooked foods and beverages, clean kitchen and dining areas, and wash dishes.
- Fast Food Preparers: Prepare and cook simple fast food items to order, often taking and serving customer orders at counters or tables.
- Managers: Managers plan, direct, coordinate, and evaluate the overall activities of organizations or their units, and formulate and review policies, laws, rules
- Hospitality, Retail and Other Services Managers: Managers who plan, organize and direct operations of establishments providing accommodation, hospitality, retail and related services.
- Hotel and Restaurant Managers: Managers who plan, organize, and direct operations of hotels and restaurants providing accommodation, meals, beverages, and hospitality services.
- Restaurant Managers: Plan, organize and direct operations of cafes, restaurants and related establishments to provide dining and catering services.
- Technicians and Associate Professionals: Perform technical tasks related to research and applying scientific, artistic, or operational methods, often requiring intermediate technical skills.
- Legal, Social, Cultural and Related Associate Professionals: Perform technical tasks supporting legal services, social work, cultural activities, food preparation, sport, and religion.
- Artistic, Cultural and Culinary Associate Professionals: Professionals combining creative, technical and cultural skills in photography, design, decoration, food preparation, and support for artistic and cul
- Chefs: Chefs design menus, create dishes, and oversee meal planning, preparation, and cooking in various settings.
- Stall and Market Salespersons: Sell goods from stalls in open-air or covered markets or other public spaces.
- Street and Related Sales and Service Workers: Workers who sell goods (excluding food) and provide various services on streets and in public places, requiring basic skills.
- Street Vendors (excluding Food): Sell a limited range of non-food goods in streets and public places such as stations or theatres.
- Street Vendors (excluding Food): Sell a limited range of non-food goods in streets and public places such as stations or cinemas.
- Plant and Machine Operators, and Assemblers: Operate and monitor industrial and agricultural machinery and equipment, drive trains and vehicles, or assemble products from components following str
- Stationary Plant and Machine Operators: Operate and monitor stationary industrial plants, machinery, and equipment that do not require mobility, ensuring proper function and adapting to mach
- Food and Related Products Machine Operators: Operators who set, operate, and attend machinery used to slaughter animals, process meat, bake, freeze, mix, and otherwise prepare food, beverages, an
- Food and Related Products Machine Operators: Operate and attend machinery used to process food, beverages, tobacco, and meat products.
- Professionals: Professionals increase knowledge, apply scientific or artistic theories, teach systematically, or combine these activities, requiring advanced skills.
- Business and Administration Professionals: Professionals who perform analytical, conceptual, and practical tasks in financial matters, human resource development, public relations, marketing, a
- Sales, Marketing and Public Relations Professionals: Professionals who plan, develop, coordinate, and implement information programs to promote organizations, goods, and services, and represent companies
- Information and Communications Technology Sales Professionals: ICT sales professionals sell computer hardware, software, and related technology goods and services at the wholesale level, providing specialized info
- Kitchen Helpers: Assist with cleaning kitchen and food preparation areas, washing dishes, preparing ingredients, and supporting food service workers.
- Technical and Medical Sales Professionals (excluding ICT): Professionals who sell industrial, medical, and pharmaceutical goods and services to businesses and other establishments, excluding ICT products.
- Shop Aalespersons: Shop salespersons sell goods and services directly to customers in retail or wholesale settings, explain product features, handle payments, and may su
- Shop Sales Assistants: Sell goods and services directly to customers, advising on product features and handling sales transactions.
- Waiters and Bartenders: Serve food and beverages in dining and drinking establishments, including bars, clubs, and transport services.
- Waiters: Waiters serve food and beverages to customers at tables in dining and drinking establishments, including clubs, institutions, ships, and passenger tra
- Business and Administration Associate Professionals: Perform technical tasks related to financial accounting, transactions, human resource development, financial instruments trading, specialized secretar
- Sales and Purchasing Agents and Brokers: Represent companies or organizations to buy and sell goods, commodities, and services, or act as independent agents connecting buyers and sellers.
- Commercial Sales Representatives: Represent companies to sell goods and services to businesses and organizations, providing product-specific information as needed.
- Door-to-door Salespersons: Salespersons who visit private homes to describe, demonstrate, and sell goods or services by going door to door.
- Craft and Related Trades Workers: Workers who use technical and practical skills to construct, maintain, and repair buildings, metal structures, machinery, tools, and produce or proces
- Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers: Workers who treat and process agricultural and fisheries raw materials into food and other products, and produce or repair goods made of wood, textile
- Food Processing and Related Trades Workers: Workers who slaughter animals, prepare meat, fish, bread, cakes, preserve fruits and vegetables, taste and grade food and beverages, or prepare tobacc
- Butchers, Fishmongers and Related Food Preparers: Professionals who slaughter animals, clean, cut, dress, and prepare meat and fish, and preserve these foods by drying, salting, or smoking.
- Administrative and Commercial Managers: Managers who plan, organize, direct, control, and coordinate financial, administrative, human resource, policy, planning, research and development, ad
- Sales, Marketing and Development Managers: Managers who plan, organize, direct and coordinate advertising, public relations, research and development, and sales and marketing activities for org
- Sales and Marketing Managers: Plan, direct, and coordinate sales and marketing activities for an organization or service providers.
- Skilled Agricultural, Forestry and Fishery Workers: Workers who grow and harvest crops, breed and tend animals, cultivate forests, and catch fish to provide food, shelter, and income for their household
- Market-oriented Skilled Agricultural Workers: Workers who plan, organize, and perform farming operations to grow and harvest crops and raise animals for sale or delivery to markets or buyers.
- Mixed Crop and Animal Producers: Plan, organize and perform farming operations to grow various crops and raise animals for sale or delivery to markets or buyers.
- Mixed Crop and Animal Producers: Plan and perform farming operations to grow various crops and raise animals for sale or delivery to markets or buyers.
- Retail and Wholesale Trade Managers: Managers who plan, organize, coordinate, and control retail or wholesale establishments, overseeing budgets, staffing, and operations.
- Retail and Wholesale Trade Managers: Managers who plan, organize, coordinate and control retail or wholesale establishments, overseeing budgets, staffing, and strategic and operational di
- Bakers, Pastry-cooks and Confectionery Makers: Make bread, cakes, pastries, and handmade confectionery using flour, sugar, chocolate, and other ingredients.
- Bartenders: Prepare, mix, and serve alcoholic and non-alcoholic drinks directly to customers at a bar or counter.
- Shopkeepers: Operate small retail shops independently or with minimal support, managing stock, pricing, sales, and records.
- Animal Producers: Plan, organize and perform farming operations to breed and raise animals for products like meat, dairy, honey, skins, or for working and recreational 
- Poultry Producers: Poultry producers plan, organize, and perform farming operations to breed and raise poultry such as chickens, turkeys, ducks, and geese for meat, eggs
- Business Services Agents: Agents who establish contacts to sell business services, carry out customs clearance, match jobseekers with vacancies, arrange contracts for performer
- Real Estate Agents and Property Managers: Arrange the sale, purchase, rental, and lease of real property on behalf of clients, usually for a commission.
- Market Gardeners and Crop Growers: Plan, organize, and perform operations to grow and harvest field crops, fruits, vegetables, and other plants for sale or delivery to markets or buyers
- Field Crop and Vegetable Growers: Plan, organize and perform farming operations to grow and harvest field crops and vegetables for sale or delivery to markets or buyers.
- Market-Oriented Skilled Forestry, Fishery and Hunting Workers: Workers who plan, organize, and carry out skilled operations in forestry, fishery, and hunting to cultivate, conserve, and exploit natural and plantat
- Fishery Workers, Hunters and Trappers: Workers who breed, raise, catch, hunt, and trap fish and animals for sale or delivery to markets or buyers.
- Aquaculture Workers: Workers who breed, raise, and cultivate fish, mussels, oysters, and other aquatic life for sale or delivery to buyers or markets.
- Health Professionals: Health professionals conduct research, develop concepts and methods, and apply scientific knowledge related to medicine, nursing, dentistry, veterinar
- Other Health Professionals: Health professionals providing services in dentistry, pharmacy, environmental health, occupational safety, physiotherapy, nutrition, hearing, speech, 
- Dieticians and Nutritionists: Professionals who assess, plan, and implement programs to improve health through food and nutrition.
- Food and Beverage Tasters and Graders: Inspect, taste, and grade agricultural products, food, and beverages to determine quality and classify them.
- Business Services Agents Not Elsewhere Classified: Agents who establish business contacts, sell business services, arrange contracts for performances or publications, sell property by auction, and orga

Answer with the path number (1 to 30), the deepest level of that path supported by the record, and your confidence.
```

## 2_full_notes (haiku_rich)

### System

```text
You classify records into the hierarchical taxonomy ISCO-08 (International Standard Classification of Occupations), according to the occupation of the person described, i.e. the job they do. You get the record's fields and a numbered list of candidate paths, each going from the broadest level (level 1) down to the most specific one. Choose the path that fits the record best. Then choose the deepest level of that path that the record's information supports: stop at a broader level when the fields do not say enough to tell the more specific categories apart, and never guess a more specific level. Give your confidence, from 0 (guess) to 1 (certain), that the category at the chosen level is correct. When category notes are given, use them: the example records show what belongs in a category, and the records after "not:" belong to the category named in brackets instead.
```

### User

```text
Record:
Job description: cooking and selling food
Industry / workplace: restaurant

Candidate paths (level number in brackets, broadest first):
1. [1] Service and Sales Workers > [2] Sales Workers > [3] Street and Market Salespersons > [4] Street Food Salespersons
2. [1] Service and Sales Workers > [2] Personal Service Workers > [3] Cooks > [4] Cooks
3. [1] Service and Sales Workers > [2] Sales Workers > [3] Other Sales Workers > [4] Food Service Counter Attendants
4. [1] Elementary Occupations > [2] Food Preparation Assistants > [3] Food Preparation Assistants > [4] Fast Food Preparers
5. [1] Managers > [2] Hospitality, Retail and Other Services Managers > [3] Hotel and Restaurant Managers > [4] Restaurant Managers
6. [1] Technicians and Associate Professionals > [2] Legal, Social, Cultural and Related Associate Professionals > [3] Artistic, Cultural and Culinary Associate Professionals > [4] Chefs
7. [1] Service and Sales Workers > [2] Sales Workers > [3] Street and Market Salespersons > [4] Stall and Market Salespersons
8. [1] Elementary Occupations > [2] Street and Related Sales and Service Workers > [3] Street Vendors (excluding Food) > [4] Street Vendors (excluding Food)
9. [1] Plant and Machine Operators, and Assemblers > [2] Stationary Plant and Machine Operators > [3] Food and Related Products Machine Operators > [4] Food and Related Products Machine Operators
10. [1] Professionals > [2] Business and Administration Professionals > [3] Sales, Marketing and Public Relations Professionals > [4] Information and Communications Technology Sales Professionals
11. [1] Elementary Occupations > [2] Food Preparation Assistants > [3] Food Preparation Assistants > [4] Kitchen Helpers
12. [1] Professionals > [2] Business and Administration Professionals > [3] Sales, Marketing and Public Relations Professionals > [4] Technical and Medical Sales Professionals (excluding ICT)
13. [1] Service and Sales Workers > [2] Sales Workers > [3] Shop Aalespersons > [4] Shop Sales Assistants
14. [1] Service and Sales Workers > [2] Personal Service Workers > [3] Waiters and Bartenders > [4] Waiters
15. [1] Technicians and Associate Professionals > [2] Business and Administration Associate Professionals > [3] Sales and Purchasing Agents and Brokers > [4] Commercial Sales Representatives
16. [1] Service and Sales Workers > [2] Sales Workers > [3] Other Sales Workers > [4] Door-to-door Salespersons
17. [1] Craft and Related Trades Workers > [2] Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers > [3] Food Processing and Related Trades Workers > [4] Butchers, Fishmongers and Related Food Preparers
18. [1] Managers > [2] Administrative and Commercial Managers > [3] Sales, Marketing and Development Managers > [4] Sales and Marketing Managers
19. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-oriented Skilled Agricultural Workers > [3] Mixed Crop and Animal Producers > [4] Mixed Crop and Animal Producers
20. [1] Managers > [2] Hospitality, Retail and Other Services Managers > [3] Retail and Wholesale Trade Managers > [4] Retail and Wholesale Trade Managers
21. [1] Craft and Related Trades Workers > [2] Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers > [3] Food Processing and Related Trades Workers > [4] Bakers, Pastry-cooks and Confectionery Makers
22. [1] Service and Sales Workers > [2] Personal Service Workers > [3] Waiters and Bartenders > [4] Bartenders
23. [1] Service and Sales Workers > [2] Sales Workers > [3] Shop Aalespersons > [4] Shopkeepers
24. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-oriented Skilled Agricultural Workers > [3] Animal Producers > [4] Poultry Producers
25. [1] Technicians and Associate Professionals > [2] Business and Administration Associate Professionals > [3] Business Services Agents > [4] Real Estate Agents and Property Managers
26. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-oriented Skilled Agricultural Workers > [3] Market Gardeners and Crop Growers > [4] Field Crop and Vegetable Growers
27. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-Oriented Skilled Forestry, Fishery and Hunting Workers > [3] Fishery Workers, Hunters and Trappers > [4] Aquaculture Workers
28. [1] Professionals > [2] Health Professionals > [3] Other Health Professionals > [4] Dieticians and Nutritionists
29. [1] Craft and Related Trades Workers > [2] Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers > [3] Food Processing and Related Trades Workers > [4] Food and Beverage Tasters and Graders
30. [1] Technicians and Associate Professionals > [2] Business and Administration Associate Professionals > [3] Business Services Agents > [4] Business Services Agents Not Elsewhere Classified

Category notes (definition, example records, records that belong elsewhere):
- Service and Sales Workers: Workers who serve people directly by providing travel, housekeeping, catering, personal care or protective services, or by selling goods in shops and markets, rather than doing office, trade, technical or production work.
  e.g. works the till at a corner shop; waits tables at a busy restaurant; looks after elderly clients in their homes
  not: bank teller counting cash and processing deposits (→ Clerical Support Workers); travel agency clerk booking flights and issuing tickets (→ Clerical Support Workers)
- Sales Workers: Workers who sell goods to customers in shops, markets, by phone or door-to-door, demonstrate products and take payments, as distinct from service providers, elementary street vendors or managers.
  e.g. works the till at a supermarket; sells shoes in a department store; stall holder at weekend farmers market
  not: sells newspapers and cigarettes from a street kiosk, no shop (→ Street and Related Sales and Service Workers); cooks and serves meals in a restaurant kitchen (→ Personal Service Workers)
- Street and Market Salespersons: Sells goods or ready-to-eat food and drinks from a market stall, kiosk or street stand, handling setup, display, payment and stock themselves.
  e.g. runs a fruit and veg stall at the weekly market; sells grilled corn from a cart on the roadside; has a stand at the farmers market selling cheese
  not: sells newspapers and phone chargers at the train station entrance (→ Street Vendors (excluding Food)); door-to-door salesman selling vacuum cleaners (→ Other Sales Workers)
- Street Food Salespersons: Cooks or assembles ready-to-eat food and drinks and sells them on the spot from carts, trays or roadside spots in public places, unlike vendors of non-food goods or staff in fixed premises.
  e.g. sells grilled corn from a cart near the station; hot dog cart owner downtown; roasts chestnuts and sells them on the corner
  not: sells phone cases and sunglasses on the sidewalk (→ Street Vendors (excluding Food)); flips burgers and fries at a burger chain kitchen (→ Fast Food Preparers)
- Personal Service Workers: Workers who provide hands-on personal services such as guiding travellers, cooking, serving food and drink, hairdressing, beauty treatment, housekeeping supervision and pet care, rather than caring for patients, cleaning as a helper or guarding property.
  e.g. works in a restaurant kitchen preparing meals; serves drinks and takes orders at a pub; cuts and colours hair at a salon
  not: helps elderly residents wash and dress in a care home (→ Personal Care Workers); cleans hotel rooms and changes bed linen (→ Cleaners and Helpers)
- Cooks: People who plan, prepare and cook full meals from recipes in restaurants, hotels, canteens or homes, unlike kitchen helpers, servers, managers, bakers or factory food machine operators.
  e.g. line cook at a busy steakhouse; I cook lunches at a school canteen; private chef for a family
  not: kitchen hand, peels potatoes and washes dishes (→ Food Preparation Assistants); waitress taking orders and serving tables (→ Waiters and Bartenders)
- Cooks: Prepares and cooks meals from recipes or under supervision in restaurants, hotels, canteens or homes, without the menu design and kitchen leadership of a chef or the simple tasks of kitchen helpers.
  e.g. line cook at a busy bistro; I cook lunches for the staff canteen; private cook for a family, prepare dinners daily
  not: head chef, designs the menu and runs the kitchen team (→ Chefs); kitchen porter, washes dishes and peels vegetables (→ Kitchen Helpers)
- Other Sales Workers: Sales workers who sell, demonstrate or serve goods and services to the public away from shops and market stalls, such as by phone, door-to-door, at fuel stations, food counters, or as models.
  e.g. sells vacuum cleaners door to door; telemarketer calling households about phone plans; pumps petrol and takes payment at filling station
  not: sells shoes in a shoe shop (→ Shop Aalespersons); sells fruit from a stall at the weekly market (→ Street and Market Salespersons)
- Food Service Counter Attendants: Serves customers across a food counter, plating or reheating simple items, packing takeaway orders and taking payment, rather than cooking to order, waiting tables or selling on the street.
  e.g. serves hot dishes behind canteen counter; works the deli counter slicing and bagging cold cuts; staff cafeteria server dishing out lunches
  not: flips burgers and fries to order at burger chain (→ Fast Food Preparers); brings plates to tables in a restaurant (→ Waiters)
- Elementary Occupations: Simple, routine manual jobs done with basic tools and physical effort, such as cleaning, labouring, hauling, helping, street selling or refuse work, with no specialised training or machine operation.
  e.g. cleans offices at night; general labourer, does whatever is needed on site; picks fruit on a farm during harvest
  not: drives a forklift in a warehouse (→ Plant and Machine Operators, and Assemblers); bricklayer building house walls (→ Craft and Related Trades Workers)
- Food Preparation Assistants: Entry-level kitchen and fast-food workers who assemble or heat simple and pre-cooked food, and clean the kitchen and wash dishes, without the skill or responsibility of cooks.
  e.g. kitchen hand in a busy restaurant; makes sandwiches at a deli counter; fast food crew, works the fryer and grill
  not: hotel room cleaner, makes beds and vacuums (→ Cleaners and Helpers); cleans office buildings in the evenings (→ Cleaners and Helpers)
- Food Preparation Assistants: Unskilled kitchen and food-counter workers who assemble simple ready-made items, heat pre-cooked food, and wash up or clean, without planning menus or cooking full meals from recipes.
  e.g. flips burgers and fries at a drive-through; kitchen hand, washes pots and pans all shift; makes sandwiches and salads at the deli counter
  not: line cook preparing dishes from recipes in a bistro (→ Cooks); takes orders and serves tables in a cafe (→ Waiters and Bartenders)
- Fast Food Preparers: Workers who assemble and cook simple standardized menu items to order in fast food outlets, working the grill, fryer and counter, unlike cooks who follow recipes or kitchen helpers who only assist.
  e.g. flips burgers and fries chips at a burger chain; makes pizzas to order at takeaway shop; works the fryer and counter at fried chicken restaurant
  not: washes dishes and peels vegetables in restaurant kitchen (→ Kitchen Helpers); cooks meals from recipes in a hotel kitchen (→ Cooks)
- Managers: People who run organizations or units by setting policy, directing staff, controlling budgets and answering for results, rather than doing the professional, technical, clerical or manual work themselves.
  e.g. runs a company with about 200 staff; department head, manages budget and team; general manager at a regional firm
  not: software engineer writing code for a bank (→ Professionals); office clerk filing invoices and answering phones (→ Clerical Support Workers)
- Hospitality, Retail and Other Services Managers: Managers who run hotels, restaurants, shops, wholesale outlets and similar service establishments, directing staff, customer service and daily operations, as opposed to production managers, corporate functional managers or frontline service workers.
  e.g. I manage a small hotel on the coast; runs a family restaurant, hires and schedules the staff; store manager at a supermarket
  not: works the front desk at a hotel, checking guests in (→ Personal Service Workers); head of marketing and sales for a software firm (→ Administrative and Commercial Managers)
- Hotel and Restaurant Managers: Managers who run hotels, restaurants and similar lodging or dining establishments, overseeing guests, food and beverage service, staff and regulatory compliance, rather than leisure venues, supervising cleaners, or serving customers directly.
  e.g. runs a boutique hotel on the coast; general manager of a busy restaurant; manages a family-owned guesthouse
  not: manages a bowling alley and arcade (→ Other Services Managers); runs a travel agency branch (→ Other Services Managers)
- Restaurant Managers: Managers who run a restaurant, café or catering outfit as a whole, handling staff, menus, budgets and compliance, rather than cooking, serving or managing hotels or other services.
  e.g. I manage a 60-seat Italian restaurant downtown; run the cafe, do rotas, ordering and hire the staff; general manager of a steakhouse chain location
  not: General manager of a 200-room beach resort hotel (→ Hotel Managers); Head chef creating dishes and cooking in a restaurant kitchen (→ Chefs)
- Technicians and Associate Professionals: Mid-level technical and supporting work that applies scientific, health, business, legal, social, cultural or computing methods under the direction of professionals, without needing a university-level degree or managing an organization.
  e.g. lab technician at a chemical plant; works as a technician, not an engineer; insurance sales agent and claims assessor
  not: civil engineer designing bridges and signing off structural calculations (→ Professionals); operates a CNC milling machine in a factory (→ Plant and Machine Operators, and Assemblers)
- Legal, Social, Cultural and Related Associate Professionals: Mid-level technical workers in legal support, social and community work, religious service, sport and fitness instruction, and artistic, cultural or culinary work, below professional level and distinct from business, science or care roles.
  e.g. paralegal at a small law firm; I help families get benefits as a community support worker; personal trainer at the local gym
  not: practising lawyer representing clients in court (→ Legal, Social and Cultural Professionals); licensed clinical social worker with a master's degree (→ Legal, Social and Cultural Professionals)
- Artistic, Cultural and Culinary Associate Professionals: Technician-level creative and cultural work such as photographing, decorating interiors, preparing museum and library collections, running kitchens as a chef, or assisting stage and screen productions.
  e.g. wedding and portrait photographer, self-employed; head chef at a hotel restaurant, plans menus; I set up displays for museum exhibitions
  not: architect designing office building interiors and structures (→ Architects, Planners, Surveyors and Designers); actor performing in a touring stage company (→ Creative and Performing Artists)
- Chefs: Skilled kitchen professionals who design menus and recipes and lead a kitchen team, supervising cooks and food quality, unlike cooks who only prepare dishes or managers who run the whole restaurant business.
  e.g. head chef at a hotel restaurant; sous chef, runs the line and orders produce; executive chef creating seasonal menus
  not: line cook following recipes at a diner (→ Cooks); dishwasher and veg peeler in a restaurant kitchen (→ Kitchen Helpers)
- Stall and Market Salespersons: Runs or staffs a fixed or semi-permanent stall in a market or public space, choosing stock and prices and selling goods, as opposed to roaming street vendors, shop staff or food sellers.
  e.g. sells vegetables at the Saturday farmers market; has a fabric stall at the covered market; runs a stand selling second-hand clothes at the flea market
  not: walks around the train station selling umbrellas and sunglasses (→ Street Vendors (excluding Food)); sells grilled corn and hot tea from a cart on the street corner (→ Street Food Salespersons)
- Street and Related Sales and Service Workers: Unskilled workers who sell non-food goods or offer simple services directly to passers-by on streets and in public places, such as shoe shiners, leaflet distributors, parking helpers and street hawkers.
  e.g. shoe shiner outside the train station; hands out flyers downtown; guides drivers into parking spaces for tips
  not: sells vegetables from a stall at the weekly market (→ Sales Workers); door-to-door salesperson for cleaning products (→ Sales Workers)
- Street Vendors (excluding Food): Itinerant sellers who hawk a small range of non-food goods, such as newspapers, trinkets or umbrellas, on streets and in public places without a fixed stall, unlike stall holders or shop staff.
  e.g. sells phone chargers and sunglasses at the train station; hawks umbrellas to commuters when it rains; sells newspapers at traffic lights
  not: runs a market stall selling second-hand clothes (→ Street and Market Salespersons); sells grilled corn and cold drinks from a street cart (→ Street and Market Salespersons)
- Street Vendors (excluding Food): Sells a small range of non-food goods such as newspapers, trinkets or umbrellas on foot or from a simple pitch in streets and public places like stations, with no fixed stall or shop.
  e.g. sells newspapers at the train station entrance; hawks cheap umbrellas to commuters when it rains; sells phone chargers and sunglasses on the sidewalk
  not: sells hot dogs and coffee from a cart on the corner (→ Street Food Salespersons); runs a clothing stall at the weekly open-air market (→ Stall and Market Salespersons)
- Plant and Machine Operators, and Assemblers: Workers who run factory plant and machines, assemble products from parts by set procedures, or drive vehicles and mobile equipment, rather than making goods by hand-craft, farming, or technical support work.
  e.g. works nights running machines at the factory; machine operator at a production plant; drives a truck for a living
  not: Hand-builds wooden furniture in own workshop (→ Craft and Related Trades Workers); Runs a dairy farm with 40 cows (→ Skilled Agricultural, Forestry and Fishery Workers)
- Stationary Plant and Machine Operators: Workers who run and monitor fixed industrial plants and machines in factories and processing works, as opposed to driving mobile machinery, doing simple manual labour, or supervising and managing production.
  e.g. I run a machine on the production line at the factory; operate a packaging machine on night shift; machine operator at a manufacturing plant, watch the gauges and fix jams
  not: drives a forklift around the warehouse (→ Drivers and Mobile Plant Operators); lab technician monitoring process control instruments at a refinery (→ Science and Engineering Associate Professionals)
- Food and Related Products Machine Operators: Operators who run and tend factory machines that slaughter, process, bake, freeze, brew or otherwise industrially make food, drinks and tobacco products, as opposed to hand-crafting them or running other kinds of plants.
  e.g. works the line at a meat packing plant; operates the big bread ovens at night; machine operator at a dairy processing plant
  not: baker kneading and shaping loaves by hand in own bakery (→ Food Processing and Related Trades Workers); butcher cutting and preparing meat cuts for shop counter (→ Food Processing and Related Trades Workers)
- Food and Related Products Machine Operators: Runs and tends machines that slaughter, cut, cook, bake, brew, mix or otherwise process food, drink and tobacco, rather than chemical, metal, plastic or farm machinery.
  e.g. runs the sausage filling machine at a meat plant; bakery oven operator, loads and monitors bread bake; tends the brewing vats and fermentation tanks
  not: monitors reactors blending paint and detergent ingredients (→ Chemical Products Plant and Machine Operators); operates furnace to refine copper ore into ingots (→ Metal Processing Plant Operators)
- Professionals: Jobs that require a university-level degree and apply or advance scientific, professional or artistic knowledge, through research, advice, design, teaching or creative work, rather than supporting, managing or operating.
  e.g. works as a university-trained professional, details not given; I have a master's degree and do research for a living; teaches at a secondary school
  not: lab technician preparing samples for analysis (→ Technicians and Associate Professionals); director of a manufacturing company, sets strategy and budgets (→ Managers)
- Business and Administration Professionals: Degree-level professionals who analyse finances, advise on organisation and personnel, and plan marketing, sales or public relations, working as specialists rather than as managers or routine technical staff.
  e.g. chartered accountant at a mid-size firm; I audit company books for a living; HR specialist designing training programmes
  not: bookkeeper posting invoices and reconciling ledgers (→ Business and Administration Associate Professionals); database developer maintaining company servers (→ Information and Communications Technology Professionals)
- Sales, Marketing and Public Relations Professionals: Professionals who promote and sell organizations, products and services through market research, advertising and PR campaigns, or technical, medical and ICT sales work, rather than managing those departments or selling over the counter.
  e.g. I work in marketing for a software firm; runs ad campaigns for local brands; sales rep for medical devices, visits hospitals
  not: head of marketing department, manages team and budget (→ Sales, Marketing and Development Managers); door-to-door salesperson selling vacuum cleaners (→ Other Sales Workers)
- Information and Communications Technology Sales Professionals: Sells computer hardware, software and IT or telecom services to businesses, using specialist technical knowledge to advise, quote, negotiate and close deals, unlike general, medical or industrial sellers or retail staff.
  e.g. Enterprise software account executive selling licences to corporate clients; Sell servers and networking equipment to businesses; Pre-sales consultant for cloud hosting packages
  not: Sells surgical instruments and medical devices to hospitals (→ Technical and Medical Sales Professionals (excluding ICT)); Sales rep for industrial machinery and tools to factories (→ Technical and Medical Sales Professionals (excluding ICT))
- Kitchen Helpers: Unskilled workers in commercial kitchens who wash dishes, clean work areas and do basic ingredient prep to support cooks, without cooking dishes or serving counter orders.
  e.g. dishwasher at a busy restaurant; peels potatoes and chops veg for the cook; kitchen porter in a hotel
  not: housemaid, cleans rooms, does laundry and cooks family dinner (→ Domestic Cleaners and Helpers); line cook grilling meat and making sauces from recipes (→ Cooks)
- Technical and Medical Sales Professionals (excluding ICT): Professionals who sell specialised industrial, medical or pharmaceutical products to hospitals, clinics, factories and other businesses, using technical knowledge of the goods rather than selling general goods or ICT products.
  e.g. Medical device sales rep, visits hospitals and surgeons; Pharmaceutical sales representative calling on doctors and pharmacies; I sell industrial pumps and valves to factories
  not: Sales rep selling office supplies and packaged foods to wholesalers (→ Commercial Sales Representatives); Account executive selling enterprise software and servers to companies (→ Information and Communications Technology Sales Professionals)
- Shop Aalespersons: Workers who sell goods directly to customers inside shops or wholesale outlets, advising, taking payment and sometimes supervising counter staff, as opposed to market stalls, field sales agents or store managers.
  e.g. works the floor at a clothing store; sells shoes in a mall shop; runs a small corner grocery she owns
  not: sells vegetables from a stall at the weekly market (→ Street and Market Salespersons); manages a supermarket, sets budgets and hires staff (→ Retail and Wholesale Trade Managers)
- Shop Sales Assistants: Employees who serve walk-in customers in a shop, advising on goods, demonstrating them, ringing up payments and keeping shelves stocked, without owning or supervising the store.
  e.g. sales assistant in a clothing store; works the floor at an electronics shop, helps customers choose phones; shop assistant at a shoe store, fits shoes and takes payment
  not: travels to companies selling office equipment on behalf of a manufacturer (→ Commercial Sales Representatives); owns a small grocery store and does her own ordering and bookkeeping (→ Shopkeepers)
- Waiters and Bartenders: People who take orders and serve food and drinks to customers at tables or a bar in restaurants, cafes, pubs and clubs, as opposed to cooking, managing, or selling from stalls.
  e.g. waitress at a family restaurant; I work front of house serving tables in a cafe; pull pints and mix cocktails at a pub
  not: runs the restaurant, hires staff and handles budgets (→ Hotel and Restaurant Managers); line cook preparing meals from recipes in a hotel kitchen (→ Cooks)
- Waiters: Takes orders and serves food and drinks to seated customers at tables in restaurants, cafes, clubs, ships or trains, rather than at a counter, bar or kitchen.
  e.g. waitress at a family restaurant; I wait tables at a busy bistro; silver service waiter in a hotel dining room
  not: mixes cocktails and pulls pints behind the bar (→ Bartenders); serves customers at a sandwich counter and makes simple sandwiches (→ Food Service Counter Attendants)
- Business and Administration Associate Professionals: Mid-level technical and support work in finance, sales and purchasing, business services, secretarial duties and regulatory administration, below professional analysis and above routine clerical recording.
  e.g. I work as a broker's assistant placing client orders; insurance sales agent, I sell policies to families; customs clearance agent at the port
  not: chartered accountant preparing audits and financial statements (→ Business and Administration Professionals); bookkeeper keeping the ledger and payroll records (→ Numerical and Material Recording Clerks)
- Sales and Purchasing Agents and Brokers: Associate-level agents who buy or sell goods, commodities and insurance for firms or as independent brokers, negotiating deals with business clients rather than serving retail shoppers or selling technical products at professional level.
  e.g. sales rep for a wholesale packaging firm; buys stock for a supermarket chain; insurance agent selling policies to families
  not: sells shoes in a retail shop (→ Shop Aalespersons); door-to-door vacuum cleaner seller (→ Other Sales Workers)
- Commercial Sales Representatives: Sales reps who visit or contact businesses and organizations to sell general goods and services, take orders and quote prices, without needing specialist technical or scientific expertise.
  e.g. travelling rep selling packaging materials to local factories; I sell office supplies to companies in the region; wholesale sales rep for a beverage distributor, visiting bars and restaurants
  not: sales assistant in a clothing store serving walk-in customers (→ Shop Sales Assistants); sells medical devices to hospitals, explains clinical specifications to surgeons (→ Technical and Medical Sales Professionals (excluding ICT))
- Door-to-door Salespersons: Sells goods or services by calling on private households unannounced, pitching and demonstrating products at the doorstep, and taking orders or payment on the spot.
  e.g. knocks on doors selling vacuum cleaners; goes house to house selling encyclopedias; door knocker for solar panel installers
  not: demonstrates kitchen mixers at a department store counter (→ Sales Demonstrators); sells shoes in a high street shop (→ Shop Sales Assistants)
- Craft and Related Trades Workers: Skilled manual workers who build, repair, make or process goods by hand or with tools, using trade skills, rather than selling, operating fixed plant, farming or doing technical support.
  e.g. I work as a bricklayer on building sites; welder at a metal fabrication shop; self-employed carpenter making custom furniture
  not: sells groceries at a market stall (→ Service and Sales Workers); runs an automated bottling line in a factory (→ Plant and Machine Operators, and Assemblers)
- Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers: Skilled manual workers who turn farm and fishery raw materials into food, or make and repair wood, textile, leather and similar goods with hand tools and simple machines, as distinct from farming, metalwork or artistic handicraft.
  e.g. works at a small bakery making bread every morning; carpenter building kitchen cabinets in a workshop; tailor altering and sewing suits for customers
  not: potter making decorated ceramic bowls to sell (→ Handicraft and Printing Workers); welder fabricating steel frames on building sites (→ Metal, Machinery and Related Trades Workers)
- Food Processing and Related Trades Workers: Skilled hands-on craft workers who turn raw ingredients into food products by slaughtering, butchering, baking, dairy making, preserving or tobacco preparation, or who taste and grade them, rather than tending machines or raising animals.
  e.g. works in a small family bakery, up before dawn; trained as a butcher, cuts and prepares meat for shop; makes cheese and butter from local milk
  not: operates the automated bread line at a factory (→ Food and Related Products Machine Operators); feeds cattle and mucks out barns on a farm (→ Agricultural, Forestry and Fishery Labourers)
- Butchers, Fishmongers and Related Food Preparers: Skilled workers who slaughter animals, cut, bone and trim meat or fish, and cure or smoke it, often selling it, rather than raising, catching or cooking it.
  e.g. Cuts and trims beef and pork at the meat counter; Works at an abattoir, slaughtering and dressing cattle; Fishmonger filleting and selling fresh fish at the market
  not: Feeds and cleans fish pens on a salmon farm (→ Fishery and Aquaculture Labourers); Raises oysters and mussels on leased sea beds to sell (→ Aquaculture Workers)
- Administrative and Commercial Managers: Managers who direct an organization's finance, administration, HR, policy, marketing, sales and similar corporate functions, as opposed to production, retail or hospitality operations or non-managerial professional and clerical work.
  e.g. head of finance at a mid-sized firm; runs the company's HR department; director of corporate strategy and planning
  not: plant manager overseeing a car parts factory (→ Production and Specialized Services Managers); manages a hotel with 80 rooms (→ Hospitality, Retail and Other Services Managers)
- Sales, Marketing and Development Managers: Managers who lead a company's sales, marketing, advertising, public relations or product research and development functions, setting policy, budgets and targets and directing the teams, rather than doing the specialist work themselves.
  e.g. head of sales for a regional distributor; marketing director at a software firm; runs the company's ad and PR department
  not: pharmaceutical sales rep visiting doctors (→ Sales, Marketing and Public Relations Professionals); marketing specialist writing campaign plans, no staff (→ Sales, Marketing and Public Relations Professionals)
- Sales and Marketing Managers: Managers who lead a company's sales and marketing function, setting sales targets, pricing and promotion plans and directing the sales and marketing staff, rather than selling or running campaigns themselves.
  e.g. head of sales for a regional furniture wholesaler; marketing director, oversees team and yearly budget; national sales manager, manages 40 reps
  not: designs advertising campaigns and analyses market research for a brand (→ Advertising and Marketing Professionals); travels to visit business clients and sells industrial packaging (→ Commercial Sales Representatives)
- Skilled Agricultural, Forestry and Fishery Workers: Skilled farm, forest and fishing work done by hand or with simple tools: growing crops, raising livestock, tending forests and catching fish, rather than running industrial machines, processing goods or advising.
  e.g. works on a farm, mostly crops and a few animals; family smallholder growing maize and beans; runs a small dairy herd and sells milk
  not: drives combine harvester for a contractor (→ Plant and Machine Operators, and Assemblers); operates machine at a fish processing plant (→ Plant and Machine Operators, and Assemblers)
- Market-oriented Skilled Agricultural Workers: Skilled farmers and growers who run their own or managed crop and livestock operations to sell produce, as opposed to hired hands doing routine tasks, household-only farmers, or foresters and fishers.
  e.g. I run a farm and sell my harvest at the wholesale market; commercial grower, supply vegetables to supermarkets; own a 200 hectare farm, wheat and some cattle
  not: seasonal fruit picker paid by the crate (→ Agricultural, Forestry and Fishery Labourers); farm hand, mucking out stables and feeding stock (→ Agricultural, Forestry and Fishery Labourers)
- Mixed Crop and Animal Producers: Farmers who run their own or leased holding growing a mix of crops and keeping animals, mainly to sell the produce on the market, rather than specialising in only crops or only livestock.
  e.g. runs a family farm with wheat and dairy cows; farmer, grows barley and keeps pigs, sells at market; mixed farm owner, arable land plus sheep
  not: grows maize and keeps a few goats just to feed her own family (→ Subsistence Mixed Crop and Livestock Farmers); runs a dairy herd, milking and calf rearing, no crop growing (→ Animal Producers)
- Mixed Crop and Animal Producers: Self-employed or owner-operating farmers who run a farm combining crop growing and animal raising, deciding production and selling the output on the market.
  e.g. I run a family farm with wheat and dairy cows, sell at market; owner of farm growing maize and raising pigs for sale; farmer, grows vegetables and keeps chickens and sheep to sell
  not: hired hand on farm, feeds animals and weeds fields (→ Mixed Crop and Livestock Farm Labourers); grows maize and keeps a few cows mainly for family food (→ Subsistence Mixed Crop and Livestock Farmers)
- Retail and Wholesale Trade Managers: Managers who run a shop, store or wholesale business, deciding stock, prices, staffing and budgets, rather than selling over the counter or managing hotels, services or corporate sales strategy.
  e.g. runs a hardware store, handles ordering and staff rosters; store manager at a big supermarket; manages a wholesale warehouse selling to restaurants
  not: manages a hotel with 80 rooms (→ Hotel and Restaurant Managers); cashier and shop assistant selling shoes on the shop floor (→ Shop Aalespersons)
- Retail and Wholesale Trade Managers: Managers who run a retail store or wholesale business as a whole, setting budgets, buying and stock policy and staffing, rather than supervising shop floor staff or owning a tiny shop.
  e.g. store manager at large supermarket; runs wholesale produce distribution business, sets buying policy; general manager of department store
  not: warehouse and logistics manager coordinating freight and storage (→ Supply, Distribution and Related Managers); shift supervisor at supermarket, oversees checkout operators (→ Shop Supervisors)
- Bakers, Pastry-cooks and Confectionery Makers: Skilled makers of bread, cakes, pastries and handmade sweets or chocolates from flour, sugar and chocolate, as opposed to dairy processors, general cooks or kitchen and fast food helpers.
  e.g. baker, up at 3am to make the morning bread; pastry chef making croissants and tarts in a patisserie; I make wedding cakes and decorate them with icing
  not: makes cheese and butter at a creamery (→ Dairy Products Makers); cook in a hotel restaurant preparing hot dinners from recipes (→ Cooks)
- Bartenders: Mixes and pours alcoholic and non-alcoholic drinks for customers at a bar or counter, handling drink orders and payments, rather than carrying food to tables or managing the venue.
  e.g. bartender at a cocktail lounge; pulls pints and pours shots at the pub; mixes drinks behind the bar at a hotel
  not: waiter bringing meals and drinks to restaurant tables (→ Waiters); runs the restaurant, schedules staff and manages budget (→ Restaurant Managers)
- Shopkeepers: Owner-operators of small retail shops who personally buy stock, set prices, serve customers and keep the books, unlike employed sales staff, supervisors or managers of larger retail operations.
  e.g. owns a small corner grocery store; runs her own flower shop with one helper; self-employed, has a little hardware shop
  not: works the till and helps customers at a clothes shop (→ Shop Sales Assistants); supervises cashiers and shelf stackers at a supermarket (→ Shop Supervisors)
- Animal Producers: Skilled farmers who breed and raise animals such as cattle, poultry, bees or horses mainly to sell the animals or their products, as opposed to subsistence or mixed crop farming, or hired labour.
  e.g. runs his own farm raising animals for market; breeds and sells animals, owns the farm; self-employed livestock rearer selling to dealers
  not: keeps a few goats and cows to feed his own family (→ Subsistence Livestock Farmers); grows wheat and keeps a herd of beef cattle for sale (→ Mixed Crop and Animal Producers)
- Poultry Producers: Skilled farmers who run their own or leased commercial operations breeding and raising chickens, turkeys, ducks or geese for meat, eggs or breeding stock, as opposed to cattle, mixed or subsistence farming.
  e.g. runs a broiler farm with four sheds; owns an egg farm, sells eggs to supermarkets; raises turkeys for the Christmas market
  not: dairy farmer, milks 120 cows twice a day (→ Livestock and Dairy Producers); hired hand cleaning chicken houses and feeding birds on a farm (→ Livestock Farm Labourers)
- Business Services Agents: Agents who arrange business services for clients, such as customs clearance and freight forwarding, event organizing, job placement, talent contracts and property letting or sales, rather than trading goods or enforcing regulations.
  e.g. customs broker clearing import shipments at the port; organizes conferences and trade shows for companies; recruitment consultant placing candidates in temp jobs
  not: sales rep buying and selling wholesale grain for a trading firm (→ Sales and Purchasing Agents and Brokers); insurance broker selling policies to small businesses (→ Sales and Purchasing Agents and Brokers)
- Real Estate Agents and Property Managers: Arranges sales, purchases, rentals and leases of land and buildings for clients, usually on commission, or manages rental properties for owners, rather than auctioning, brokering commodities or giving legal advice.
  e.g. estate agent selling houses on commission; letting agent showing flats to prospective tenants; property manager handling rents and tenant complaints for landlords
  not: auctioneer selling houses and land at public auction (→ Business Services Agents Not Elsewhere Classified); conveyancing solicitor drafting property transfer deeds and giving legal advice (→ Legal Professionals Not Elsewhere Classified)
- Market Gardeners and Crop Growers: Skilled growers who run their own or a leased plot to produce field crops, vegetables, fruit, nursery plants or flowers for sale on the market, without livestock.
  e.g. I grow vegetables and sell them at the farmers market; runs a 40 hectare wheat and barley farm; owns a small orchard, sells apples to supermarkets
  not: grows maize and beans mainly to feed her family (→ Subsistence Crop Farmers); dairy and cereal farm owner, cows plus barley (→ Mixed Crop and Animal Producers)
- Field Crop and Vegetable Growers: Independent skilled growers who run their own or rented land to raise one main kind of field crop or vegetable, such as grain, potatoes or lettuce, for sale on the market.
  e.g. I grow wheat and barley and sell it to the grain elevator; own 40 hectares of potatoes, sell to supermarkets; vegetable grower, mostly carrots and onions for wholesale
  not: grows maize and beans on a small plot to feed her family (→ Subsistence Crop Farmers); farmer with wheat fields, a few apple trees and vegetables, all sold (→ Mixed Crop Growers)
- Market-Oriented Skilled Forestry, Fishery and Hunting Workers: Skilled forestry, fishing, aquaculture and hunting workers who run their own or an employer's operations to sell the catch, timber or game, as opposed to unskilled labour, farming or subsistence work.
  e.g. I run a small trawler and sell the catch at the port; works in forestry, felling and managing timber stands; fish farmer with several ponds, sells to restaurants
  not: general hand planting seedlings and clearing brush, day work (→ Agricultural, Forestry and Fishery Labourers); grows wheat and barley and sells the harvest to a mill (→ Market-oriented Skilled Agricultural Workers)
- Fishery Workers, Hunters and Trappers: Skilled workers who raise fish and aquatic life or catch fish and hunt or trap wild animals mainly to sell the catch or products on the market.
  e.g. I work on a fishing boat and we sell the catch at the market; commercial fisherman, own small boat; trap fur animals and sell pelts to dealers
  not: deckhand on a cargo ship, mooring and cleaning decks (→ Ships' Deck Crews and Related Workers); fish only for own family's meals, a few sales for cash (→ Subsistence Fishers, Hunters, Trappers and Gatherers)
- Aquaculture Workers: Skilled workers who independently breed, rear and harvest fish, shellfish and other aquatic life in farms, ponds or sea cages for sale, rather than catching wild stock or doing only routine labour.
  e.g. runs a trout farm selling to restaurants; oyster farmer, tends seabeds and harvests for market; salmon cage farmer off the coast
  not: general hand on fish farm, feeds and sorts fish under supervision (→ Fishery and Aquaculture Labourers); manager of large salmon farming company, plans production and staff (→ Aquaculture and Fisheries Production Managers)
- Health Professionals: University-level clinical and scientific health practitioners such as doctors, nurses, midwives, dentists, vets and pharmacists who diagnose, treat, prevent illness and plan care, rather than assisting under their direction.
  e.g. works as a doctor at the city hospital; registered nurse on a surgical ward; I run a small dental practice
  not: nursing assistant helping patients wash and eat at a care home (→ Personal Care Workers); medical laboratory technician running blood tests (→ Health Associate Professionals)
- Other Health Professionals: University-trained health professionals in dentistry, pharmacy, physiotherapy, nutrition, hearing, speech, vision, and environmental or occupational health, as distinct from doctors, nurses, traditional healers, and technician-level support staff.
  e.g. works as a dentist in a private clinic; pharmacist at the hospital dispensary; physio helping patients recover after knee surgery
  not: dental assistant preparing trays and cleaning instruments (→ Other Health Associate Professionals); pharmacy technician filling prescription orders under supervision (→ Medical and Pharmaceutical Technicians)
- Dieticians and Nutritionists: Health professionals who assess nutritional needs and plan diets or food programs to improve or treat health, rather than cooking meals or providing general nursing or alternative therapy.
  e.g. clinical dietitian at the hospital, plans patient diets; I advise people on weight loss and healthy eating; nutritionist for a school district, designs healthy lunch programs
  not: cook preparing lunches in a hospital kitchen from set recipes (→ Cooks); head chef creating the menu for a hotel restaurant (→ Chefs)
- Food and Beverage Tasters and Graders: Workers who taste, smell and inspect food, drink or farm produce in production to judge its quality, assign grades and reject substandard lots, rather than preparing or serving it.
  e.g. Tastes wine batches and rates them for quality; Grades tea leaves by aroma and flavour; Inspects cheese wheels and assigns quality grade
  not: Sorts and grades ceramic tiles for cracks and colour (→ Product Graders and Testers (except Foods and Beverages)); Tests finished leather goods for defects before shipping (→ Product Graders and Testers (except Foods and Beverages))
- Business Services Agents Not Elsewhere Classified: Associate-level agents who sell advertising space, broker performer or publication contracts, run property auctions or organize group tours, rather than selling goods or managing teams.
  e.g. Sells ad space for a regional newspaper; Booking agent for bands and stage performers; Auctioneer at weekly furniture and estate sales
  not: Visits companies to sell industrial pumps and explain specs (→ Commercial Sales Representatives); Manages the facilities and office services department of a large firm (→ Business Services and Administration Managers Not Elsewhere Classified)

Answer with the path number (1 to 30), the deepest level of that path supported by the record, and your confidence.
```

## 3_short_definition_and_not (not_notes)

### System

```text
You classify records into the hierarchical taxonomy ISCO-08 (International Standard Classification of Occupations), according to the occupation of the person described, i.e. the job they do. You get the record's fields and a numbered list of candidate paths, each going from the broadest level (level 1) down to the most specific one. Choose the path that fits the record best. Then choose the deepest level of that path that the record's information supports: stop at a broader level when the fields do not say enough to tell the more specific categories apart, and never guess a more specific level. Give your confidence, from 0 (guess) to 1 (certain), that the category at the chosen level is correct. When category notes are given, use them: the example records show what belongs in a category, and the records after "not:" belong to the category named in brackets instead.

Coding conventions:
- Agriculture and fishing: code only major group 6 unless both the crop or animal type and whether production is market-oriented (61x/62x) or subsistence (63x) are stated.
- Bananas and other fruit trees are tree and shrub crops (6112), not field crops (6111).
```

### User

```text
Record:
Job description: cooking and selling food
Industry / workplace: restaurant

Candidate paths (level number in brackets, broadest first):
1. [1] Service and Sales Workers > [2] Sales Workers > [3] Street and Market Salespersons > [4] Street Food Salespersons
2. [1] Service and Sales Workers > [2] Personal Service Workers > [3] Cooks > [4] Cooks
3. [1] Service and Sales Workers > [2] Sales Workers > [3] Other Sales Workers > [4] Food Service Counter Attendants
4. [1] Elementary Occupations > [2] Food Preparation Assistants > [3] Food Preparation Assistants > [4] Fast Food Preparers
5. [1] Managers > [2] Hospitality, Retail and Other Services Managers > [3] Hotel and Restaurant Managers > [4] Restaurant Managers
6. [1] Technicians and Associate Professionals > [2] Legal, Social, Cultural and Related Associate Professionals > [3] Artistic, Cultural and Culinary Associate Professionals > [4] Chefs
7. [1] Service and Sales Workers > [2] Sales Workers > [3] Street and Market Salespersons > [4] Stall and Market Salespersons
8. [1] Elementary Occupations > [2] Street and Related Sales and Service Workers > [3] Street Vendors (excluding Food) > [4] Street Vendors (excluding Food)
9. [1] Plant and Machine Operators, and Assemblers > [2] Stationary Plant and Machine Operators > [3] Food and Related Products Machine Operators > [4] Food and Related Products Machine Operators
10. [1] Professionals > [2] Business and Administration Professionals > [3] Sales, Marketing and Public Relations Professionals > [4] Information and Communications Technology Sales Professionals
11. [1] Elementary Occupations > [2] Food Preparation Assistants > [3] Food Preparation Assistants > [4] Kitchen Helpers
12. [1] Professionals > [2] Business and Administration Professionals > [3] Sales, Marketing and Public Relations Professionals > [4] Technical and Medical Sales Professionals (excluding ICT)
13. [1] Service and Sales Workers > [2] Sales Workers > [3] Shop Aalespersons > [4] Shop Sales Assistants
14. [1] Service and Sales Workers > [2] Personal Service Workers > [3] Waiters and Bartenders > [4] Waiters
15. [1] Technicians and Associate Professionals > [2] Business and Administration Associate Professionals > [3] Sales and Purchasing Agents and Brokers > [4] Commercial Sales Representatives
16. [1] Service and Sales Workers > [2] Sales Workers > [3] Other Sales Workers > [4] Door-to-door Salespersons
17. [1] Craft and Related Trades Workers > [2] Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers > [3] Food Processing and Related Trades Workers > [4] Butchers, Fishmongers and Related Food Preparers
18. [1] Managers > [2] Administrative and Commercial Managers > [3] Sales, Marketing and Development Managers > [4] Sales and Marketing Managers
19. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-oriented Skilled Agricultural Workers > [3] Mixed Crop and Animal Producers > [4] Mixed Crop and Animal Producers
20. [1] Managers > [2] Hospitality, Retail and Other Services Managers > [3] Retail and Wholesale Trade Managers > [4] Retail and Wholesale Trade Managers
21. [1] Craft and Related Trades Workers > [2] Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers > [3] Food Processing and Related Trades Workers > [4] Bakers, Pastry-cooks and Confectionery Makers
22. [1] Service and Sales Workers > [2] Personal Service Workers > [3] Waiters and Bartenders > [4] Bartenders
23. [1] Service and Sales Workers > [2] Sales Workers > [3] Shop Aalespersons > [4] Shopkeepers
24. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-oriented Skilled Agricultural Workers > [3] Animal Producers > [4] Poultry Producers
25. [1] Technicians and Associate Professionals > [2] Business and Administration Associate Professionals > [3] Business Services Agents > [4] Real Estate Agents and Property Managers
26. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-oriented Skilled Agricultural Workers > [3] Market Gardeners and Crop Growers > [4] Field Crop and Vegetable Growers
27. [1] Skilled Agricultural, Forestry and Fishery Workers > [2] Market-Oriented Skilled Forestry, Fishery and Hunting Workers > [3] Fishery Workers, Hunters and Trappers > [4] Aquaculture Workers
28. [1] Professionals > [2] Health Professionals > [3] Other Health Professionals > [4] Dieticians and Nutritionists
29. [1] Craft and Related Trades Workers > [2] Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers > [3] Food Processing and Related Trades Workers > [4] Food and Beverage Tasters and Graders
30. [1] Technicians and Associate Professionals > [2] Business and Administration Associate Professionals > [3] Business Services Agents > [4] Business Services Agents Not Elsewhere Classified

Category notes (definition, records that belong elsewhere):
- Service and Sales Workers: Workers who serve people directly by providing travel, housekeeping, catering, personal care or protective services, or by selling goods in shops and markets, rather than doing office, trade, technical or production work.
  not: bank teller counting cash and processing deposits (→ Clerical Support Workers); travel agency clerk booking flights and issuing tickets (→ Clerical Support Workers)
- Sales Workers: Workers who sell goods to customers in shops, markets, by phone or door-to-door, demonstrate products and take payments, as distinct from service providers, elementary street vendors or managers.
  not: sells newspapers and cigarettes from a street kiosk, no shop (→ Street and Related Sales and Service Workers); cooks and serves meals in a restaurant kitchen (→ Personal Service Workers)
- Street and Market Salespersons: Sells goods or ready-to-eat food and drinks from a market stall, kiosk or street stand, handling setup, display, payment and stock themselves.
  not: sells newspapers and phone chargers at the train station entrance (→ Street Vendors (excluding Food)); door-to-door salesman selling vacuum cleaners (→ Other Sales Workers)
- Street Food Salespersons: Cooks or assembles ready-to-eat food and drinks and sells them on the spot from carts, trays or roadside spots in public places, unlike vendors of non-food goods or staff in fixed premises.
  not: sells phone cases and sunglasses on the sidewalk (→ Street Vendors (excluding Food)); flips burgers and fries at a burger chain kitchen (→ Fast Food Preparers)
- Personal Service Workers: Workers who provide hands-on personal services such as guiding travellers, cooking, serving food and drink, hairdressing, beauty treatment, housekeeping supervision and pet care, rather than caring for patients, cleaning as a helper or guarding property.
  not: helps elderly residents wash and dress in a care home (→ Personal Care Workers); cleans hotel rooms and changes bed linen (→ Cleaners and Helpers)
- Cooks: People who plan, prepare and cook full meals from recipes in restaurants, hotels, canteens or homes, unlike kitchen helpers, servers, managers, bakers or factory food machine operators.
  not: kitchen hand, peels potatoes and washes dishes (→ Food Preparation Assistants); waitress taking orders and serving tables (→ Waiters and Bartenders)
- Cooks: Prepares and cooks meals from recipes or under supervision in restaurants, hotels, canteens or homes, without the menu design and kitchen leadership of a chef or the simple tasks of kitchen helpers.
  not: head chef, designs the menu and runs the kitchen team (→ Chefs); kitchen porter, washes dishes and peels vegetables (→ Kitchen Helpers)
- Other Sales Workers: Sales workers who sell, demonstrate or serve goods and services to the public away from shops and market stalls, such as by phone, door-to-door, at fuel stations, food counters, or as models.
  not: sells shoes in a shoe shop (→ Shop Aalespersons); sells fruit from a stall at the weekly market (→ Street and Market Salespersons)
- Food Service Counter Attendants: Serves customers across a food counter, plating or reheating simple items, packing takeaway orders and taking payment, rather than cooking to order, waiting tables or selling on the street.
  not: flips burgers and fries to order at burger chain (→ Fast Food Preparers); brings plates to tables in a restaurant (→ Waiters)
- Elementary Occupations: Simple, routine manual jobs done with basic tools and physical effort, such as cleaning, labouring, hauling, helping, street selling or refuse work, with no specialised training or machine operation.
  not: drives a forklift in a warehouse (→ Plant and Machine Operators, and Assemblers); bricklayer building house walls (→ Craft and Related Trades Workers)
- Food Preparation Assistants: Entry-level kitchen and fast-food workers who assemble or heat simple and pre-cooked food, and clean the kitchen and wash dishes, without the skill or responsibility of cooks.
  not: hotel room cleaner, makes beds and vacuums (→ Cleaners and Helpers); cleans office buildings in the evenings (→ Cleaners and Helpers)
- Food Preparation Assistants: Unskilled kitchen and food-counter workers who assemble simple ready-made items, heat pre-cooked food, and wash up or clean, without planning menus or cooking full meals from recipes.
  not: line cook preparing dishes from recipes in a bistro (→ Cooks); takes orders and serves tables in a cafe (→ Waiters and Bartenders)
- Fast Food Preparers: Workers who assemble and cook simple standardized menu items to order in fast food outlets, working the grill, fryer and counter, unlike cooks who follow recipes or kitchen helpers who only assist.
  not: washes dishes and peels vegetables in restaurant kitchen (→ Kitchen Helpers); cooks meals from recipes in a hotel kitchen (→ Cooks)
- Managers: People who run organizations or units by setting policy, directing staff, controlling budgets and answering for results, rather than doing the professional, technical, clerical or manual work themselves.
  not: software engineer writing code for a bank (→ Professionals); office clerk filing invoices and answering phones (→ Clerical Support Workers)
- Hospitality, Retail and Other Services Managers: Managers who run hotels, restaurants, shops, wholesale outlets and similar service establishments, directing staff, customer service and daily operations, as opposed to production managers, corporate functional managers or frontline service workers.
  not: works the front desk at a hotel, checking guests in (→ Personal Service Workers); head of marketing and sales for a software firm (→ Administrative and Commercial Managers)
- Hotel and Restaurant Managers: Managers who run hotels, restaurants and similar lodging or dining establishments, overseeing guests, food and beverage service, staff and regulatory compliance, rather than leisure venues, supervising cleaners, or serving customers directly.
  not: manages a bowling alley and arcade (→ Other Services Managers); runs a travel agency branch (→ Other Services Managers)
- Restaurant Managers: Managers who run a restaurant, café or catering outfit as a whole, handling staff, menus, budgets and compliance, rather than cooking, serving or managing hotels or other services.
  not: General manager of a 200-room beach resort hotel (→ Hotel Managers); Head chef creating dishes and cooking in a restaurant kitchen (→ Chefs)
- Technicians and Associate Professionals: Mid-level technical and supporting work that applies scientific, health, business, legal, social, cultural or computing methods under the direction of professionals, without needing a university-level degree or managing an organization.
  not: civil engineer designing bridges and signing off structural calculations (→ Professionals); operates a CNC milling machine in a factory (→ Plant and Machine Operators, and Assemblers)
- Legal, Social, Cultural and Related Associate Professionals: Mid-level technical workers in legal support, social and community work, religious service, sport and fitness instruction, and artistic, cultural or culinary work, below professional level and distinct from business, science or care roles.
  not: practising lawyer representing clients in court (→ Legal, Social and Cultural Professionals); licensed clinical social worker with a master's degree (→ Legal, Social and Cultural Professionals)
- Artistic, Cultural and Culinary Associate Professionals: Technician-level creative and cultural work such as photographing, decorating interiors, preparing museum and library collections, running kitchens as a chef, or assisting stage and screen productions.
  not: architect designing office building interiors and structures (→ Architects, Planners, Surveyors and Designers); actor performing in a touring stage company (→ Creative and Performing Artists)
- Chefs: Skilled kitchen professionals who design menus and recipes and lead a kitchen team, supervising cooks and food quality, unlike cooks who only prepare dishes or managers who run the whole restaurant business.
  not: line cook following recipes at a diner (→ Cooks); dishwasher and veg peeler in a restaurant kitchen (→ Kitchen Helpers)
- Stall and Market Salespersons: Runs or staffs a fixed or semi-permanent stall in a market or public space, choosing stock and prices and selling goods, as opposed to roaming street vendors, shop staff or food sellers.
  not: walks around the train station selling umbrellas and sunglasses (→ Street Vendors (excluding Food)); sells grilled corn and hot tea from a cart on the street corner (→ Street Food Salespersons)
- Street and Related Sales and Service Workers: Unskilled workers who sell non-food goods or offer simple services directly to passers-by on streets and in public places, such as shoe shiners, leaflet distributors, parking helpers and street hawkers.
  not: sells vegetables from a stall at the weekly market (→ Sales Workers); door-to-door salesperson for cleaning products (→ Sales Workers)
- Street Vendors (excluding Food): Itinerant sellers who hawk a small range of non-food goods, such as newspapers, trinkets or umbrellas, on streets and in public places without a fixed stall, unlike stall holders or shop staff.
  not: runs a market stall selling second-hand clothes (→ Street and Market Salespersons); sells grilled corn and cold drinks from a street cart (→ Street and Market Salespersons)
- Street Vendors (excluding Food): Sells a small range of non-food goods such as newspapers, trinkets or umbrellas on foot or from a simple pitch in streets and public places like stations, with no fixed stall or shop.
  not: sells hot dogs and coffee from a cart on the corner (→ Street Food Salespersons); runs a clothing stall at the weekly open-air market (→ Stall and Market Salespersons)
- Plant and Machine Operators, and Assemblers: Workers who run factory plant and machines, assemble products from parts by set procedures, or drive vehicles and mobile equipment, rather than making goods by hand-craft, farming, or technical support work.
  not: Hand-builds wooden furniture in own workshop (→ Craft and Related Trades Workers); Runs a dairy farm with 40 cows (→ Skilled Agricultural, Forestry and Fishery Workers)
- Stationary Plant and Machine Operators: Workers who run and monitor fixed industrial plants and machines in factories and processing works, as opposed to driving mobile machinery, doing simple manual labour, or supervising and managing production.
  not: drives a forklift around the warehouse (→ Drivers and Mobile Plant Operators); lab technician monitoring process control instruments at a refinery (→ Science and Engineering Associate Professionals)
- Food and Related Products Machine Operators: Operators who run and tend factory machines that slaughter, process, bake, freeze, brew or otherwise industrially make food, drinks and tobacco products, as opposed to hand-crafting them or running other kinds of plants.
  not: baker kneading and shaping loaves by hand in own bakery (→ Food Processing and Related Trades Workers); butcher cutting and preparing meat cuts for shop counter (→ Food Processing and Related Trades Workers)
- Food and Related Products Machine Operators: Runs and tends machines that slaughter, cut, cook, bake, brew, mix or otherwise process food, drink and tobacco, rather than chemical, metal, plastic or farm machinery.
  not: monitors reactors blending paint and detergent ingredients (→ Chemical Products Plant and Machine Operators); operates furnace to refine copper ore into ingots (→ Metal Processing Plant Operators)
- Professionals: Jobs that require a university-level degree and apply or advance scientific, professional or artistic knowledge, through research, advice, design, teaching or creative work, rather than supporting, managing or operating.
  not: lab technician preparing samples for analysis (→ Technicians and Associate Professionals); director of a manufacturing company, sets strategy and budgets (→ Managers)
- Business and Administration Professionals: Degree-level professionals who analyse finances, advise on organisation and personnel, and plan marketing, sales or public relations, working as specialists rather than as managers or routine technical staff.
  not: bookkeeper posting invoices and reconciling ledgers (→ Business and Administration Associate Professionals); database developer maintaining company servers (→ Information and Communications Technology Professionals)
- Sales, Marketing and Public Relations Professionals: Professionals who promote and sell organizations, products and services through market research, advertising and PR campaigns, or technical, medical and ICT sales work, rather than managing those departments or selling over the counter.
  not: head of marketing department, manages team and budget (→ Sales, Marketing and Development Managers); door-to-door salesperson selling vacuum cleaners (→ Other Sales Workers)
- Information and Communications Technology Sales Professionals: Sells computer hardware, software and IT or telecom services to businesses, using specialist technical knowledge to advise, quote, negotiate and close deals, unlike general, medical or industrial sellers or retail staff.
  not: Sells surgical instruments and medical devices to hospitals (→ Technical and Medical Sales Professionals (excluding ICT)); Sales rep for industrial machinery and tools to factories (→ Technical and Medical Sales Professionals (excluding ICT))
- Kitchen Helpers: Unskilled workers in commercial kitchens who wash dishes, clean work areas and do basic ingredient prep to support cooks, without cooking dishes or serving counter orders.
  not: housemaid, cleans rooms, does laundry and cooks family dinner (→ Domestic Cleaners and Helpers); line cook grilling meat and making sauces from recipes (→ Cooks)
- Technical and Medical Sales Professionals (excluding ICT): Professionals who sell specialised industrial, medical or pharmaceutical products to hospitals, clinics, factories and other businesses, using technical knowledge of the goods rather than selling general goods or ICT products.
  not: Sales rep selling office supplies and packaged foods to wholesalers (→ Commercial Sales Representatives); Account executive selling enterprise software and servers to companies (→ Information and Communications Technology Sales Professionals)
- Shop Aalespersons: Workers who sell goods directly to customers inside shops or wholesale outlets, advising, taking payment and sometimes supervising counter staff, as opposed to market stalls, field sales agents or store managers.
  not: sells vegetables from a stall at the weekly market (→ Street and Market Salespersons); manages a supermarket, sets budgets and hires staff (→ Retail and Wholesale Trade Managers)
- Shop Sales Assistants: Employees who serve walk-in customers in a shop, advising on goods, demonstrating them, ringing up payments and keeping shelves stocked, without owning or supervising the store.
  not: travels to companies selling office equipment on behalf of a manufacturer (→ Commercial Sales Representatives); owns a small grocery store and does her own ordering and bookkeeping (→ Shopkeepers)
- Waiters and Bartenders: People who take orders and serve food and drinks to customers at tables or a bar in restaurants, cafes, pubs and clubs, as opposed to cooking, managing, or selling from stalls.
  not: runs the restaurant, hires staff and handles budgets (→ Hotel and Restaurant Managers); line cook preparing meals from recipes in a hotel kitchen (→ Cooks)
- Waiters: Takes orders and serves food and drinks to seated customers at tables in restaurants, cafes, clubs, ships or trains, rather than at a counter, bar or kitchen.
  not: mixes cocktails and pulls pints behind the bar (→ Bartenders); serves customers at a sandwich counter and makes simple sandwiches (→ Food Service Counter Attendants)
- Business and Administration Associate Professionals: Mid-level technical and support work in finance, sales and purchasing, business services, secretarial duties and regulatory administration, below professional analysis and above routine clerical recording.
  not: chartered accountant preparing audits and financial statements (→ Business and Administration Professionals); bookkeeper keeping the ledger and payroll records (→ Numerical and Material Recording Clerks)
- Sales and Purchasing Agents and Brokers: Associate-level agents who buy or sell goods, commodities and insurance for firms or as independent brokers, negotiating deals with business clients rather than serving retail shoppers or selling technical products at professional level.
  not: sells shoes in a retail shop (→ Shop Aalespersons); door-to-door vacuum cleaner seller (→ Other Sales Workers)
- Commercial Sales Representatives: Sales reps who visit or contact businesses and organizations to sell general goods and services, take orders and quote prices, without needing specialist technical or scientific expertise.
  not: sales assistant in a clothing store serving walk-in customers (→ Shop Sales Assistants); sells medical devices to hospitals, explains clinical specifications to surgeons (→ Technical and Medical Sales Professionals (excluding ICT))
- Door-to-door Salespersons: Sells goods or services by calling on private households unannounced, pitching and demonstrating products at the doorstep, and taking orders or payment on the spot.
  not: demonstrates kitchen mixers at a department store counter (→ Sales Demonstrators); sells shoes in a high street shop (→ Shop Sales Assistants)
- Craft and Related Trades Workers: Skilled manual workers who build, repair, make or process goods by hand or with tools, using trade skills, rather than selling, operating fixed plant, farming or doing technical support.
  not: sells groceries at a market stall (→ Service and Sales Workers); runs an automated bottling line in a factory (→ Plant and Machine Operators, and Assemblers)
- Food Processing, Woodworking, Garment and Other Craft and Related Trades Workers: Skilled manual workers who turn farm and fishery raw materials into food, or make and repair wood, textile, leather and similar goods with hand tools and simple machines, as distinct from farming, metalwork or artistic handicraft.
  not: potter making decorated ceramic bowls to sell (→ Handicraft and Printing Workers); welder fabricating steel frames on building sites (→ Metal, Machinery and Related Trades Workers)
- Food Processing and Related Trades Workers: Skilled hands-on craft workers who turn raw ingredients into food products by slaughtering, butchering, baking, dairy making, preserving or tobacco preparation, or who taste and grade them, rather than tending machines or raising animals.
  not: operates the automated bread line at a factory (→ Food and Related Products Machine Operators); feeds cattle and mucks out barns on a farm (→ Agricultural, Forestry and Fishery Labourers)
- Butchers, Fishmongers and Related Food Preparers: Skilled workers who slaughter animals, cut, bone and trim meat or fish, and cure or smoke it, often selling it, rather than raising, catching or cooking it.
  not: Feeds and cleans fish pens on a salmon farm (→ Fishery and Aquaculture Labourers); Raises oysters and mussels on leased sea beds to sell (→ Aquaculture Workers)
- Administrative and Commercial Managers: Managers who direct an organization's finance, administration, HR, policy, marketing, sales and similar corporate functions, as opposed to production, retail or hospitality operations or non-managerial professional and clerical work.
  not: plant manager overseeing a car parts factory (→ Production and Specialized Services Managers); manages a hotel with 80 rooms (→ Hospitality, Retail and Other Services Managers)
- Sales, Marketing and Development Managers: Managers who lead a company's sales, marketing, advertising, public relations or product research and development functions, setting policy, budgets and targets and directing the teams, rather than doing the specialist work themselves.
  not: pharmaceutical sales rep visiting doctors (→ Sales, Marketing and Public Relations Professionals); marketing specialist writing campaign plans, no staff (→ Sales, Marketing and Public Relations Professionals)
- Sales and Marketing Managers: Managers who lead a company's sales and marketing function, setting sales targets, pricing and promotion plans and directing the sales and marketing staff, rather than selling or running campaigns themselves.
  not: designs advertising campaigns and analyses market research for a brand (→ Advertising and Marketing Professionals); travels to visit business clients and sells industrial packaging (→ Commercial Sales Representatives)
- Skilled Agricultural, Forestry and Fishery Workers: Skilled farm, forest and fishing work done by hand or with simple tools: growing crops, raising livestock, tending forests and catching fish, rather than running industrial machines, processing goods or advising.
  not: drives combine harvester for a contractor (→ Plant and Machine Operators, and Assemblers); operates machine at a fish processing plant (→ Plant and Machine Operators, and Assemblers)
- Market-oriented Skilled Agricultural Workers: Skilled farmers and growers who run their own or managed crop and livestock operations to sell produce, as opposed to hired hands doing routine tasks, household-only farmers, or foresters and fishers.
  not: seasonal fruit picker paid by the crate (→ Agricultural, Forestry and Fishery Labourers); farm hand, mucking out stables and feeding stock (→ Agricultural, Forestry and Fishery Labourers)
- Mixed Crop and Animal Producers: Farmers who run their own or leased holding growing a mix of crops and keeping animals, mainly to sell the produce on the market, rather than specialising in only crops or only livestock.
  not: grows maize and keeps a few goats just to feed her own family (→ Subsistence Mixed Crop and Livestock Farmers); runs a dairy herd, milking and calf rearing, no crop growing (→ Animal Producers)
- Mixed Crop and Animal Producers: Self-employed or owner-operating farmers who run a farm combining crop growing and animal raising, deciding production and selling the output on the market.
  not: hired hand on farm, feeds animals and weeds fields (→ Mixed Crop and Livestock Farm Labourers); grows maize and keeps a few cows mainly for family food (→ Subsistence Mixed Crop and Livestock Farmers)
- Retail and Wholesale Trade Managers: Managers who run a shop, store or wholesale business, deciding stock, prices, staffing and budgets, rather than selling over the counter or managing hotels, services or corporate sales strategy.
  not: manages a hotel with 80 rooms (→ Hotel and Restaurant Managers); cashier and shop assistant selling shoes on the shop floor (→ Shop Aalespersons)
- Retail and Wholesale Trade Managers: Managers who run a retail store or wholesale business as a whole, setting budgets, buying and stock policy and staffing, rather than supervising shop floor staff or owning a tiny shop.
  not: warehouse and logistics manager coordinating freight and storage (→ Supply, Distribution and Related Managers); shift supervisor at supermarket, oversees checkout operators (→ Shop Supervisors)
- Bakers, Pastry-cooks and Confectionery Makers: Skilled makers of bread, cakes, pastries and handmade sweets or chocolates from flour, sugar and chocolate, as opposed to dairy processors, general cooks or kitchen and fast food helpers.
  not: makes cheese and butter at a creamery (→ Dairy Products Makers); cook in a hotel restaurant preparing hot dinners from recipes (→ Cooks)
- Bartenders: Mixes and pours alcoholic and non-alcoholic drinks for customers at a bar or counter, handling drink orders and payments, rather than carrying food to tables or managing the venue.
  not: waiter bringing meals and drinks to restaurant tables (→ Waiters); runs the restaurant, schedules staff and manages budget (→ Restaurant Managers)
- Shopkeepers: Owner-operators of small retail shops who personally buy stock, set prices, serve customers and keep the books, unlike employed sales staff, supervisors or managers of larger retail operations.
  not: works the till and helps customers at a clothes shop (→ Shop Sales Assistants); supervises cashiers and shelf stackers at a supermarket (→ Shop Supervisors)
- Animal Producers: Skilled farmers who breed and raise animals such as cattle, poultry, bees or horses mainly to sell the animals or their products, as opposed to subsistence or mixed crop farming, or hired labour.
  not: keeps a few goats and cows to feed his own family (→ Subsistence Livestock Farmers); grows wheat and keeps a herd of beef cattle for sale (→ Mixed Crop and Animal Producers)
- Poultry Producers: Skilled farmers who run their own or leased commercial operations breeding and raising chickens, turkeys, ducks or geese for meat, eggs or breeding stock, as opposed to cattle, mixed or subsistence farming.
  not: dairy farmer, milks 120 cows twice a day (→ Livestock and Dairy Producers); hired hand cleaning chicken houses and feeding birds on a farm (→ Livestock Farm Labourers)
- Business Services Agents: Agents who arrange business services for clients, such as customs clearance and freight forwarding, event organizing, job placement, talent contracts and property letting or sales, rather than trading goods or enforcing regulations.
  not: sales rep buying and selling wholesale grain for a trading firm (→ Sales and Purchasing Agents and Brokers); insurance broker selling policies to small businesses (→ Sales and Purchasing Agents and Brokers)
- Real Estate Agents and Property Managers: Arranges sales, purchases, rentals and leases of land and buildings for clients, usually on commission, or manages rental properties for owners, rather than auctioning, brokering commodities or giving legal advice.
  not: auctioneer selling houses and land at public auction (→ Business Services Agents Not Elsewhere Classified); conveyancing solicitor drafting property transfer deeds and giving legal advice (→ Legal Professionals Not Elsewhere Classified)
- Market Gardeners and Crop Growers: Skilled growers who run their own or a leased plot to produce field crops, vegetables, fruit, nursery plants or flowers for sale on the market, without livestock.
  not: grows maize and beans mainly to feed her family (→ Subsistence Crop Farmers); dairy and cereal farm owner, cows plus barley (→ Mixed Crop and Animal Producers)
- Field Crop and Vegetable Growers: Independent skilled growers who run their own or rented land to raise one main kind of field crop or vegetable, such as grain, potatoes or lettuce, for sale on the market.
  not: grows maize and beans on a small plot to feed her family (→ Subsistence Crop Farmers); farmer with wheat fields, a few apple trees and vegetables, all sold (→ Mixed Crop Growers)
- Market-Oriented Skilled Forestry, Fishery and Hunting Workers: Skilled forestry, fishing, aquaculture and hunting workers who run their own or an employer's operations to sell the catch, timber or game, as opposed to unskilled labour, farming or subsistence work.
  not: general hand planting seedlings and clearing brush, day work (→ Agricultural, Forestry and Fishery Labourers); grows wheat and barley and sells the harvest to a mill (→ Market-oriented Skilled Agricultural Workers)
- Fishery Workers, Hunters and Trappers: Skilled workers who raise fish and aquatic life or catch fish and hunt or trap wild animals mainly to sell the catch or products on the market.
  not: deckhand on a cargo ship, mooring and cleaning decks (→ Ships' Deck Crews and Related Workers); fish only for own family's meals, a few sales for cash (→ Subsistence Fishers, Hunters, Trappers and Gatherers)
- Aquaculture Workers: Skilled workers who independently breed, rear and harvest fish, shellfish and other aquatic life in farms, ponds or sea cages for sale, rather than catching wild stock or doing only routine labour.
  not: general hand on fish farm, feeds and sorts fish under supervision (→ Fishery and Aquaculture Labourers); manager of large salmon farming company, plans production and staff (→ Aquaculture and Fisheries Production Managers)
- Health Professionals: University-level clinical and scientific health practitioners such as doctors, nurses, midwives, dentists, vets and pharmacists who diagnose, treat, prevent illness and plan care, rather than assisting under their direction.
  not: nursing assistant helping patients wash and eat at a care home (→ Personal Care Workers); medical laboratory technician running blood tests (→ Health Associate Professionals)
- Other Health Professionals: University-trained health professionals in dentistry, pharmacy, physiotherapy, nutrition, hearing, speech, vision, and environmental or occupational health, as distinct from doctors, nurses, traditional healers, and technician-level support staff.
  not: dental assistant preparing trays and cleaning instruments (→ Other Health Associate Professionals); pharmacy technician filling prescription orders under supervision (→ Medical and Pharmaceutical Technicians)
- Dieticians and Nutritionists: Health professionals who assess nutritional needs and plan diets or food programs to improve or treat health, rather than cooking meals or providing general nursing or alternative therapy.
  not: cook preparing lunches in a hospital kitchen from set recipes (→ Cooks); head chef creating the menu for a hotel restaurant (→ Chefs)
- Food and Beverage Tasters and Graders: Workers who taste, smell and inspect food, drink or farm produce in production to judge its quality, assign grades and reject substandard lots, rather than preparing or serving it.
  not: Sorts and grades ceramic tiles for cracks and colour (→ Product Graders and Testers (except Foods and Beverages)); Tests finished leather goods for defects before shipping (→ Product Graders and Testers (except Foods and Beverages))
- Business Services Agents Not Elsewhere Classified: Associate-level agents who sell advertising space, broker performer or publication contracts, run property auctions or organize group tours, rather than selling goods or managing teams.
  not: Visits companies to sell industrial pumps and explain specs (→ Commercial Sales Representatives); Manages the facilities and office services department of a large firm (→ Business Services and Administration Managers Not Elsewhere Classified)

Answer with the path number (1 to 30), the deepest level of that path supported by the record, and your confidence.
```
