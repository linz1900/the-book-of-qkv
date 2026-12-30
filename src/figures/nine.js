// The Book of QKV · T12. Data shared with the approved lab/T12/model/traces.json.
// Schedule, architecture and generation adapted from the author's original interactive
// chapter. The stored forward passes never change when a mask is edited locally.
;(function(){
'use strict';
const traces = {"records": [{"tokens": ["I", "like", "tea"], "layers": [{"q": [[[-0.12122657150030136, 0.4274801015853882, 0.503654956817627, -0.11903303116559982], [0.46370798349380493, 0.1693010777235031, -0.4062557816505432, 0.02571156620979309], [0.5798711776733398, -0.20618568360805511, -0.7056624293327332, 0.3406114876270294]], [[-0.6810221076011658, -0.5430931448936462, -0.6000568270683289, 0.6893947124481201], [-0.21313947439193726, -0.9435674548149109, -0.7161245942115784, 0.435802161693573], [0.007777750492095947, -1.9907164573669434, -1.0780153274536133, -0.5416813492774963]]], "k": [[[0.8387699723243713, -0.5531023740768433, -0.12553411722183228, 0.5111384987831116], [0.45560088753700256, -0.3399181067943573, -0.14613239467144012, 0.25958701968193054], [0.29823631048202515, 0.2854127287864685, 0.14469414949417114, 0.4228111207485199]], [[-1.0912792682647705, 0.7411673665046692, 0.577463686466217, 0.7502912282943726], [-1.2174159288406372, -1.3519337177276611, -0.8136256337165833, 0.4194283187389374], [0.6886370182037354, 0.3491421639919281, -0.2323894202709198, 0.23186442255973816]]], "v": [[[0.9855445623397827, -0.2814864218235016, 0.3104313910007477, -1.0073751211166382], [-1.9003257751464844, -0.15095171332359314, -1.1641943454742432, 0.6652579307556152], [0.18918250501155853, 0.16589988768100739, -0.8538106083869934, 0.2361089587211609]], [[0.7919469475746155, 0.5271020531654358, -0.5451557040214539, -0.0724027007818222], [-1.434403896331787, -1.0490800142288208, 0.3980880081653595, 0.8276376724243164], [-0.6992533206939697, -0.4914451837539673, 0.1878865510225296, -1.1208269596099854]]], "scores": [[[-0.2310948520898819, -0.15251944959163666, 0.05420076847076416], [0.17972230911254883, 0.10987940430641174, 0.06935177743434906], [0.43155232071876526, 0.2629072666168213, 0.07799986004829407]], [[0.2556990385055542, 1.1703431606292725, -0.17965039610862732], [-0.27665209770202637, 1.1502825021743774, -0.10437408089637756], [-1.2564376592636108, 1.6658761501312256, -0.2823821008205414]]], "weights": [[[1.0, 0.0, 0.0], [0.5174536108970642, 0.482546329498291, 0.0], [0.3926191031932831, 0.3316880464553833, 0.275692880153656]], [[1.0, 0.0, 0.0], [0.19357675313949585, 0.8064232468605042, 0.0], [0.04497838765382767, 0.8358889818191528, 0.11913265287876129]]], "heads": [[[0.9855445623397827, -0.2814864218235016, 0.3104313910007477, -1.0073751211166382], [-0.4070216417312622, -0.2184973657131195, -0.4011438488960266, -0.20025214552879333], [-0.19121548533439636, -0.11484840512275696, -0.499657541513443, -0.10976305603981018]], [[0.7919469475746155, 0.5271020531654358, -0.5451557040214539, -0.0724027007818222], [-1.0034340620040894, -0.7439678311347961, 0.2154979556798935, 0.653410792350769], [-1.2466858625411987, -0.9117534160614014, 0.33062058687210083, 0.555029571056366]]], "u": [[-1.2651861906051636, -0.0029085874557495117, -0.4782685339450836, -2.742241382598877, -1.8711910247802734, -0.9402347803115845, -1.925853967666626, 0.28804534673690796], [1.3621225357055664, 0.274264931678772, -0.8450607657432556, 1.3204412460327148, -0.2988591194152832, 0.9278360605239868, 2.064356803894043, 2.3288826942443848], [0.9858115315437317, 2.2521791458129883, -0.48990434408187866, 2.61004638671875, 0.8490727543830872, 0.4671732187271118, 0.22827601432800293, 1.3019688129425049]], "h": [[-2.38854718208313, -0.48634636402130127, -1.4889154434204102, -3.2495312690734863, -3.0955302715301514, -0.8929435610771179, -2.804841995239258, -0.9840705990791321], [0.23996245861053467, -1.0140489339828491, -1.2308499813079834, 4.082544326782227, -4.326411724090576, -0.10606777667999268, 4.240595817565918, 4.460616111755371], [0.9033809900283813, 2.3704469203948975, -0.7724951505661011, 2.544721841812134, 0.6025319695472717, 0.3491987884044647, -0.09547269344329834, 1.4861762523651123]]}, {"q": [[[0.820934534072876, 1.0645824670791626, 2.1266956329345703, -0.8156080842018127], [0.14801731705665588, -0.834338366985321, 0.615095853805542, 1.3411308526992798], [2.376856803894043, -0.19267016649246216, -3.0203943252563477, 2.4702277183532715]], [[1.5607719421386719, 1.0633435249328613, 1.069416880607605, -1.4071896076202393], [-0.8272820711135864, -0.2838698923587799, 0.6033594608306885, 1.037520408630371], [3.3045620918273926, -0.8349016904830933, -2.519103527069092, 3.573578119277954]]], "k": [[[-0.43317845463752747, -0.13039250671863556, 0.8861256837844849, 0.36542242765426636], [0.5286001563072205, -0.2862524390220642, 0.13295428454875946, 1.933268666267395], [-1.3456941843032837, -0.2214716672897339, -0.3266522288322449, -0.4568615257740021]], [[3.4859817028045654, -0.4707287549972534, -3.8466732501983643, 1.6884809732437134], [-2.437743902206421, -0.12747108936309814, 1.9683092832565308, -0.4221881926059723], [-1.514474630355835, -3.1797735691070557, 1.922424077987671, 0.08135702461004257]]], "v": [[[0.7885788679122925, -2.159942150115967, 0.565284788608551, 1.1253999471664429], [-1.0130894184112549, -0.14442512392997742, -0.47681185603141785, -0.03888123482465744], [-1.0584025382995605, 1.2924457788467407, -1.9290268421173096, -0.5260668992996216]], [[1.7272781133651733, 0.45126214623451233, 0.49117130041122437, 2.0847160816192627], [0.34689435362815857, -0.3269321918487549, -0.33959585428237915, -0.6407557129859924], [0.8414800763130188, 0.6559225916862488, 1.0111016035079956, -1.3191630840301514]]], "scores": [[[0.5460267066955566, -0.5824146866798401, -0.8312857747077942], [0.5399025678634644, 1.4958096742630005, -0.4140186309814453], [-1.3891264200210571, 2.842799186706543, -1.6488924026489258]], [[-0.7747170925140381, -0.6206328868865967, -1.901776671409607], [-1.6596786975860596, 1.4012281894683838, 1.699931025505066], [13.818370819091797, -7.208173751831055, -3.450963258743286]]], "weights": [[[1.0, 0.0, 0.0], [0.2776983976364136, 0.7223015427589417, 0.0], [0.014160112477838993, 0.9749191403388977, 0.010920732282102108]], [[1.0, 0.0, 0.0], [0.04474892094731331, 0.9552510976791382, 0.0], [1.0, 7.383932354443346e-10, 3.1624466600987944e-08]]], "heads": [[[0.7885788679122925, -2.159942150115967, 0.565284788608551, 1.1253999471664429], [-0.5127689242362976, -0.7041309475898743, -0.1874232441186905, 0.28443777561187744], [-0.988072395324707, -0.15727338194847107, -0.4779149293899536, -0.027715306729078293]], [[1.7272781133651733, 0.45126214623451233, 0.49117130041122437, 2.0847160816192627], [0.4086650609970093, -0.29210883378982544, -0.3024199306964874, -0.5187938213348389], [1.7272781133651733, 0.4512621760368347, 0.49117133021354675, 2.0847160816192627]]], "u": [[-4.8695478439331055, -3.455277919769287, -3.2198076248168945, -2.701608657836914, -4.620151519775391, 1.0283620357513428, -3.1779870986938477, -2.7246546745300293], [0.45724284648895264, -0.8225579857826233, -2.301659345626831, 4.069653511047363, -3.972855567932129, -0.4385344982147217, 4.088088035583496, 4.91742467880249], [-1.764485239982605, 1.7886381149291992, -0.6744546890258789, 4.00713586807251, 0.16775768995285034, 3.161116123199463, 1.3005796670913696, -1.2735908031463623]], "h": [[-4.3922553062438965, -3.576502799987793, -4.172008991241455, -3.9419384002685547, -4.911049842834473, 0.9165528416633606, -4.705727577209473, -3.9802002906799316], [0.03781363368034363, -1.0219568014144897, -2.0335545539855957, 4.27849817276001, -4.810216903686523, -0.1667206585407257, 4.9267706871032715, 4.314386367797852], [-3.6532583236694336, 4.07695198059082, -0.5311672687530518, 5.682833671569824, 3.0846517086029053, 3.175842523574829, -0.05044138431549072, -3.6693289279937744]]}], "ids": [1, 2, 3], "embedding": [[-0.8289337754249573, 1.4668855667114258, -0.5869375467300415, -1.3886747360229492, -0.8729653358459473, -0.7667770385742188, -1.055737018585205, 0.6164757609367371], [1.2955067157745361, -0.3532404899597168, -0.24922282993793488, 0.37032926082611084, -0.9547524452209473, 0.8214720487594604, 1.1678109169006348, 1.8512173891067505], [0.9204819202423096, 1.4149656295776367, 0.19870953261852264, 1.496842622756958, 0.14333753287792206, 0.2132955640554428, -0.6305407285690308, 0.8329796195030212]], "logits": [[-1.299360752105713, -1.547023892402649, 8.359099388122559, -0.7239615321159363, -0.32924842834472656, -1.2645183801651, -2.2275524139404297, -0.8799667358398438, 7.666506290435791, -0.4985511898994446, -2.241816759109497], [-1.7807631492614746, -2.5429508686065674, -1.5024471282958984, 6.6962971687316895, -2.231898307800293, -1.7859036922454834, -1.6114449501037598, 6.69551944732666, -3.1227269172668457, -2.2688050270080566, -2.476576328277588], [-1.5142881870269775, -1.844897985458374, -1.3908360004425049, -1.1754422187805176, 7.94666051864624, -2.0081310272216797, -0.14197182655334473, -2.2539379596710205, -1.5437222719192505, -2.1596579551696777, -2.1084084510803223]]}, {"tokens": ["We", "like", "tea"], "layers": [{"q": [[[-0.9181464910507202, 0.2802298367023468, 0.9121860861778259, 0.9164504408836365], [0.46370798349380493, 0.1693010777235031, -0.4062557816505432, 0.02571156620979309], [0.5798711776733398, -0.20618568360805511, -0.7056624293327332, 0.3406114876270294]], [[-0.3151610493659973, -1.2405213117599487, 0.04888863489031792, 0.3164312243461609], [-0.21313947439193726, -0.9435674548149109, -0.7161245942115784, 0.435802161693573], [0.007777750492095947, -1.9907164573669434, -1.0780153274536133, -0.5416813492774963]]], "k": [[[0.8394023180007935, 0.06927569955587387, 0.769957423210144, 0.4465940296649933], [0.45560088753700256, -0.3399181067943573, -0.14613239467144012, 0.25958701968193054], [0.29823631048202515, 0.2854127287864685, 0.14469414949417114, 0.4228111207485199]], [[-1.0278993844985962, 0.15403394401073456, 1.204034447669983, -0.38570043444633484], [-1.2174159288406372, -1.3519337177276611, -0.8136256337165833, 0.4194283187389374], [0.6886370182037354, 0.3491421639919281, -0.2323894202709198, 0.23186442255973816]]], "v": [[[1.4296070337295532, -1.3561882972717285, 0.22244010865688324, -1.7477681636810303], [-1.9003257751464844, -0.15095171332359314, -1.1641943454742432, 0.6652579307556152], [0.18918250501155853, 0.16589988768100739, -0.8538106083869934, 0.2361089587211609]], [[0.8315261006355286, 0.7776862382888794, -0.8288902640342712, -0.10021515935659409], [-1.434403896331787, -1.0490800142288208, 0.3980880081653595, 0.8276376724243164], [-0.6992533206939697, -0.4914451837539673, 0.1878865510225296, -1.1208269596099854]]], "scores": [[[0.18017227947711945, -0.20448240637779236, 0.16281497478485107], [0.04982447996735573, 0.10987940430641174, 0.06935177743434906], [0.04062329977750778, 0.2629072666168213, 0.07799986004829407]], [[0.03484369069337845, 1.0768638849258423, -0.29407092928886414], [-0.4782916307449341, 1.1502825021743774, -0.10437408089637756], [-0.7018367052078247, 1.6658761501312256, -0.2823821008205414]]], "weights": [[[1.0, 0.0, 0.0], [0.48499077558517456, 0.5150092244148254, 0.0], [0.3042278587818146, 0.37995806336402893, 0.3158140182495117]], [[1.0, 0.0, 0.0], [0.16402578353881836, 0.8359741568565369, 0.0], [0.07579152286052704, 0.8089195489883423, 0.11528891324996948]]], "heads": [[[1.4296070337295532, -1.3561882972717285, 0.22244010865688324, -1.7477681636810303], [-0.2853391170501709, -0.7354803085327148, -0.49168941378593445, -0.5050374269485474], [-0.22737132012844086, -0.41755205392837524, -0.6443178653717041, -0.20438310503959656]], [[0.8315261006355286, 0.7776862382888794, -0.8288902640342712, -0.10021515935659409], [-1.0627328157424927, -0.7494431734085083, 0.19683192670345306, 0.6754457950592041], [-1.1779108047485352, -0.8463374972343445, 0.2808595895767212, 0.5326778888702393]]], "u": [[-2.1573877334594727, -1.892135739326477, -1.4357314109802246, -2.5863442420959473, -2.7754127979278564, 1.203576683998108, -2.2795584201812744, -1.4036914110183716], [1.4112991094589233, -0.09250080585479736, -1.1516844034194946, 1.1685011386871338, -0.3743925094604492, 0.742205023765564, 2.101212978363037, 2.280240774154663], [1.0718071460723877, 2.0731592178344727, -0.6411281228065491, 2.4862537384033203, 0.8205053210258484, 0.353015661239624, 0.2487686276435852, 1.335845708847046]], "h": [[-4.639573097229004, -3.2624635696411133, -3.7418127059936523, -3.681913375854492, -4.737784385681152, 2.4514899253845215, -3.9113073348999023, -6.041271686553955], [0.2181565761566162, -1.5031359195709229, -1.5194116830825806, 4.174527168273926, -4.680050373077393, -0.3486834764480591, 4.54208517074585, 4.5672101974487305], [0.9581968784332275, 2.1486093997955322, -0.9212007522583008, 2.488220691680908, 0.44616377353668213, 0.17579452693462372, 0.002497345209121704, 1.5903841257095337]]}, {"q": [[[0.963557779788971, 0.6434081196784973, 2.1057326793670654, -0.8497697710990906], [0.09886735677719116, -0.7681287527084351, 0.8169301152229309, 1.1831040382385254], [2.392732620239258, -0.25507330894470215, -2.8251078128814697, 2.3938815593719482]], [[1.500103235244751, 1.631330966949463, 0.42637816071510315, -1.6194281578063965], [-0.8194928169250488, -0.137876957654953, 0.6860200762748718, 0.8943275809288025], [3.2769968509674072, -0.8096997737884521, -2.383826494216919, 3.5632970333099365]]], "k": [[[0.8023891448974609, 0.07857503741979599, -0.8182940483093262, 1.4872938394546509], [0.6121024489402771, -0.3639613687992096, 0.12340448796749115, 2.0281317234039307], [-1.2038028240203857, -0.2174074351787567, -0.270764023065567, -0.31880491971969604]], [[2.5614750385284424, -1.2212958335876465, -3.0504162311553955, 0.04022425413131714], [-2.2255539894104004, -0.06381571292877197, 1.8649061918258667, -0.4346468150615692], [-1.6193857192993164, -3.1112170219421387, 1.930775761604309, 0.08511827886104584]]], "v": [[[1.1681464910507202, -1.719639539718628, 1.0557520389556885, 0.07898229360580444], [-0.9827193021774292, -0.21264104545116425, -0.38528895378112793, -0.003851562272757292], [-1.1227869987487793, 1.2236407995224, -1.9463255405426025, -0.45472514629364014]], [[-0.21381959319114685, -0.7311388850212097, -1.4413403272628784, -0.25223833322525024], [0.3558509349822998, -0.4198557734489441, -0.3916270434856415, -0.645963191986084], [0.9831708073616028, 0.6265324354171753, 1.0332359075546265, -1.3272104263305664]]], "scores": [[[-1.0816309452056885, -0.5539839267730713, -0.7995306253433228], [0.5550543069839478, 1.4201948642730713, -0.27519726753234863], [3.886017322540283, 3.0319552421569824, -1.4115835428237915]], [[0.2421841323375702, -0.9718153476715088, -3.4096362590789795], [-1.9936976432800293, 1.3616352081298828, 1.578357458114624], [8.398911476135254, -6.61792516708374, -3.5434513092041016]]], "weights": [[[1.0, 0.0, 0.0], [0.29626646637916565, 0.7037335634231567, 0.0], [0.6989654302597046, 0.2975371778011322, 0.0034973325673490763]], [[1.0, 0.0, 0.0], [0.033720962703228, 0.9662789702415466, 0.0], [0.999993085861206, 3.00793118412912e-07, 6.508707429020433e-06]]], "heads": [[[1.1681464910507202, -1.719639539718628, 1.0557520389556885, 0.07898229360580444], [-0.3454899191856384, -0.6591141819953918, 0.0416431725025177, 0.020689330995082855], [0.5201717019081116, -1.2609577178955078, 0.6164894104003906, 0.052469585090875626]], [[-0.21381959319114685, -0.7311388850212097, -1.4413403272628784, -0.25223833322525024], [0.3366410732269287, -0.43035250902175903, -0.42702436447143555, -0.6326863765716553], [-0.21381162106990814, -0.7311298847198486, -1.4413237571716309, -0.2522454261779785]]], "u": [[-3.6671361923217773, -4.1210503578186035, -5.469964504241943, -5.119332313537598, -5.665716171264648, 0.6703391075134277, -5.727967262268066, -4.374114513397217], [0.582056999206543, -1.2796491384506226, -2.518213987350464, 3.984386444091797, -4.357426166534424, -0.9028844237327576, 4.2099761962890625, 5.208502769470215], [1.931884765625, 1.9210247993469238, -2.354811668395996, 1.3452348709106445, -0.11442571878433228, -1.327174425125122, -1.2658400535583496, 2.99111008644104]], "h": [[-4.127682685852051, -4.8767547607421875, -5.8402934074401855, -5.5847954750061035, -6.178038120269775, 1.1633455753326416, -6.530972957611084, -5.467523097991943], [0.21395260095596313, -1.438846468925476, -2.2330784797668457, 4.179532527923584, -5.162458896636963, -0.6386433839797974, 5.082732200622559, 4.580988883972168], [5.743496894836426, 2.629023551940918, -4.861686706542969, -0.522429347038269, 4.928966522216797, -2.0712103843688965, -5.9192376136779785, 6.5900421142578125]]}], "ids": [5, 2, 3], "embedding": [[-1.7536269426345825, 0.6646860837936401, -1.0128899812698364, -0.5856347680091858, -1.397350788116455, 1.8403290510177612, -1.3162319660186768, -0.9139133095741272], [1.2955067157745361, -0.3532404899597168, -0.24922282993793488, 0.37032926082611084, -0.9547524452209473, 0.8214720487594604, 1.1678109169006348, 1.8512173891067505], [0.9204819202423096, 1.4149656295776367, 0.19870953261852264, 1.496842622756958, 0.14333753287792206, 0.2132955640554428, -0.6305407285690308, 0.8329796195030212]], "logits": [[-1.1054980754852295, -1.329719066619873, 8.387785911560059, -0.8531937599182129, -0.5750797986984253, -1.1518700122833252, -1.6524147987365723, -0.9947728514671326, 7.694746494293213, -0.26736652851104736, -2.099905014038086], [-1.6291862726211548, -2.3748085498809814, -1.293285608291626, 6.775177478790283, -2.6594860553741455, -1.6336181163787842, -1.5654189586639404, 6.77622127532959, -2.8766610622406006, -2.2606539726257324, -2.350717067718506], [-0.3473826050758362, -0.8681211471557617, -1.6656169891357422, -0.24681752920150757, 0.6174085140228271, -1.1948435306549072, 9.789803504943848, -0.40827834606170654, -1.5658599138259888, 0.7214215397834778, -1.064602017402649]]}], "sentences": ["I like tea .", "I like milk .", "I enjoy coffee .", "We like tea too", "We like milk too", "We enjoy coffee too"], "vocab": ["?", "I", "like", "tea", ".", "We", "too", "milk", "enjoy", "coffee", "!"]};
const figures = {};

// time
;(function () {
  'use strict';
  const tokens = ['I', 'like', 'tea', '.'];
  const positions = [1, 2, 3, 4];
  const steps = [1, 2, 3];
  const localize = lang => (zh, en) => lang === 1 ? en : zh;
  function mount(host, type, contents) {
    const root = document.createElement('div');
    root.className = 'tctime tc-' + type;
    root.innerHTML = contents;
    host.replaceChildren(root);
    return root;
  }
  function key(color, text) {
    return `<span class="tc-key tc-${color}">${text}</span>`;
  }

  // A grid cell consumes one idealized round. Its parents must finish first.
  const earliest = (recurrent, layer, p) => recurrent ? layer + p - 1 : layer;
  function dependencies(recurrent) {
    // Keep text in ordinary HTML so it stays legible at narrow widths.
    const x = p => 40 + 80 * (p - 1);
    const y = l => 182 - 81 * l;
    let links = '';
    for (const l of [1, 2]) {
      for (const p of positions) {
        const t = earliest(recurrent, l, p);
        const end = y(l) + 19;
        const start = y(l - 1) - (l === 1 ? 13 : 18);
        const sources = recurrent ? [p] : positions.slice(0, p);
        const paths = sources.map(q => {
          const tx = x(p);
          const sx = x(q) + (p - q) * 4;
          return `M${sx} ${start} C${sx} ${start-18} ${tx} ${end+19} ${tx} ${end+3}`;
        }).join('');
        links += `<g data-col="${p}" data-t="${t}"><path d="${paths}"/><path class="tc-head" d="M${x(p)-4} ${end+5}l4 -6 4 6Z"/>`;
        if (recurrent && p > 1) {
          links += `<path d="M${x(p)-57} ${y(l)}h29"/><path class="tc-head" d="M${x(p)-30} ${y(l)-4}l7 4 -7 4Z"/>`;
        }
        links += '</g>';
      }
    }
    return `<svg viewBox="0 0 320 202" preserveAspectRatio="none" aria-hidden="true">${links}</svg>`;
  }

  figures.mountSchedule = function (host, lang) {
    const tr = localize(lang);
    function diagram(recurrent) {
      const n = recurrent ? 5 : 2;
      const title = recurrent ? 'RNN' : tr('因果 Transformer', 'Causal Transformer');
      const note = recurrent
        ? tr('同一层内，每个位置都要等前一个位置传来状态。LSTM 也要逐步传递记忆单元的状态。', 'Each position waits for the state on its left. An LSTM also passes its cell state one step at a time.')
        : tr('位置 3 只读取前一层的位置 1 至 3，无需等待本层的前两个位置算完。', 'Position 3 reads positions 1–3 in the layer below. It can start without waiting for positions 1 and 2 in its own layer.');
      const rowLabel = l => l ? tr(`第 ${l} 层`, `Layer ${l}`) : tr('输入', 'Input');
      const rows = [2,1,0].map(l => `<div class="tc-layer"><span>${rowLabel(l)}</span>${positions.map(p => {
        if (!l) return `<span class="tc-word" data-col="${p}">${tokens[p-1]}</span>`;
        const t = earliest(recurrent, l, p);
        const desc = tr(`${rowLabel(l)}，位置 ${p}，查看第 ${t} 轮`,`${rowLabel(l)}, position ${p}, show round ${t}`);
        return `<button type="button" class="tc-cell" data-col="${p}" data-t="${t}" aria-label="${desc}">${t}</button>`;
      }).join('')}</div>`).join('');
      return `<div class="tc-model">
        <div class="tc-bar"><span class="tc-title">${title}</span><span class="tc-metric">${tr(n+' 轮',n+' rounds')}</span></div>
        <div class="tc-net">${dependencies(recurrent)}${rows}</div>
        <div class="tc-now" aria-live="polite"></div>
        <div class="tc-note">${note}</div>
      </div>`;
    }
    const label = tr('选择轮次','Select round');
    const root = mount(host, 'schedule', `
      <div class="tc-bar tc-controls">
        <div class="tc-steps" role="group" aria-label="${label}"><span>${label}</span>
          ${[1,2,3,4,5].map(i => `<button type="button" data-t="${i}">${i}</button>`).join('')}
        </div>
        <div class="tc-keys">${key('ready',tr('已完成','Done'))}${key('live',tr('本轮计算','Computing'))}${key('wait',tr('等待中','Waiting'))}</div>
      </div>
      <button type="button" class="tc-known" aria-pressed="true"></button>
      <div class="tc-pair">${diagram(true)}${diagram(false)}</div>
      <div class="tc-foot">${tr('假设每个格子的计算耗时一轮，数字标出它最早能在哪一轮计算。这里比较的是依赖关系，实际耗时还取决于硬件和运算量。','Each cell takes one round. Its number marks the earliest round it can run. Actual speed also depends on hardware and the work per cell.')}</div>`);
    let known = true, current = 2;
    const knownButton = root.querySelector('.tc-known');
    function update(round) {
      current=round;
      knownButton.setAttribute('aria-pressed',String(known));
      knownButton.textContent=known ? tr('第 4 个输入已知 · 隐藏它','Fourth input known · Hide it') : tr('第 4 个输入未知 · 给出它','Fourth input missing · Reveal it');
      root.querySelectorAll('[data-col="4"]').forEach(el=>{
        if(el.matches('button')){
          el.disabled=!known;
          el.textContent=known?el.dataset.t:'–';
        } else if(el.matches('g')) el.style.visibility=known?'visible':'hidden';
        else el.textContent=known?'.':'?';
      });
      root.querySelectorAll('.tc-metric').forEach((el,i)=>{
        const n=i===0?(known?5:4):2;
        el.textContent=tr(n+' 轮',n+' rounds')+(!known?tr(' · 前三项',' · prefix of 3'):'');
      });
      root.querySelectorAll('[data-t]').forEach(el => {
        const delta = el.disabled ? Infinity : Number(el.dataset.t) - round;
        el.dataset.state = delta === 0 ? 'active' : delta < 0 ? 'done' : 'next';
        if (el.tagName === 'BUTTON') el.setAttribute('aria-pressed', String(!delta));
      });
      const [rnn, causal] = root.querySelectorAll('.tc-now');
      rnn.textContent = [1,2].map(l => {
        const p = round - l + 1;
        return positions.includes(p) && (known||p!==4) ? tr(`第 ${l} 层算位置 ${p}`,`Layer ${l} at position ${p}`) : '';
      }).filter(Boolean).join(tr('，', ' · ')) || tr('第 4 个位置仍在等待输入','Position 4 still awaits input');
      causal.textContent = round <= 2
        ? tr(`第 ${round} 层的 ${known?4:3} 个位置可并行计算`,`Layer ${round} processes ${known?4:3} positions in parallel`)
        : tr('两层的已知输入都在第 2 轮结束时算完','Both layers finished the known prefix by the end of round 2');
    }
    knownButton.onclick=()=>{ known=!known; update(current) };
    root.querySelectorAll('button[data-t]').forEach(b => b.addEventListener('click', () => update(+b.dataset.t)));
    update(2);
  };

  figures.mountGeneration = function (host, lang) {
    const tr = localize(lang);
    const phase = k => k === 1 ? tr('预填充', 'Prefill') : tr('解码 ', 'Decode ') + (k - 1);
    const word = (token, kind) => `<span class="tc-tok ${kind}">${token}</span>`;
    const cols = steps.map(k => `
      <button type="button" class="tc-col" data-step="${k}" aria-label="${tr('输入','Input')} ${tokens[k-1]}, ${tr('目标','target')} ${tokens[k]}">
        ${word(tokens[k-1], 'tc-input')}
        <span class="tc-down" aria-hidden="true"></span>
        ${word(tokens[k], 'tc-target')}
      </button>`).join('');
    const rows = steps.map(k => `
      <button type="button" class="tc-genrow" data-step="${k}">
        <span class="tc-phase">${phase(k)}</span>
        ${tokens.map((tok,i) => i < k ? word(tok, 'tc-kv') : i === k ? word(tok,'tc-choice') : '<span></span>').join('')}
      </button>`).join('');
    const root = mount(host,'generation',`
      <div class="tc-pair">
        <div class="tc-train">
          <div class="tc-bar"><span class="tc-title">${tr('训练','Training')}</span><span class="tc-metric">${tr('一次前向计算','One forward pass')}</span></div>
          <div class="tc-cols">
            <div class="tc-labels"><span>${tr('输入','Input')}</span><span>${tr('目标','Target')}</span></div>
            ${cols}
          </div>
          <div class="tc-note">${tr('每列的目标都是原句中的下一个词元。三个位置可并行计算损失，因果掩码会遮住各自右侧的输入。', 'Each target is the next token in the sentence. All three losses can be computed together. The causal mask hides later inputs from each position.')}</div>
        </div>
        <div class="tc-generate">
          <div class="tc-bar"><span class="tc-title">${tr('自回归生成','Generation')}</span>
            <button type="button" class="tc-switch" role="switch" aria-checked="true"><span class="tc-track"></span>${tr('KV 缓存','KV cache')}</button>
          </div>
          <div class="tc-rows">${rows}</div>
          <div class="tc-keys">${key('fresh',tr('计算 K/V','Compute K/V'))}${key('old',tr('复用 K/V','Reuse K/V'))}${key('picked',tr('选出','Chosen'))}</div>
          <div class="tc-aside">${tr('点选一行，查看对应的训练目标。生成结果仅作示例。','Select a row to match it to a target. Token choices are illustrative.')}</div>
        </div>
      </div>
      <div class="tc-foot" aria-live="polite" aria-atomic="true">
        <div class="tc-explain"></div>
        <div class="tc-count"></div>
      </div>`);
    let active = 2;
    const cache = root.querySelector('.tc-switch');
    function update() {
      const enabled = cache.getAttribute('aria-checked') === 'true';
      const reused = enabled ? active - 1 : 0;
      const computed = active - reused;
      const chosen = tokens[active], input = tokens[active-1];
      root.querySelectorAll('[data-step]').forEach(b => {
        const k = Number(b.dataset.step);
        b.setAttribute('aria-pressed', String(k === active));
        b.querySelectorAll('.tc-kv').forEach((tok,i) => {
          tok.classList.toggle('tc-reuse', enabled && i < k - 1);
        });
        if (b.classList.contains('tc-genrow')) {
          const prefix = tokens.slice(0,k).join(' ');
          b.setAttribute('aria-label',tr(`${phase(k)}，输入 ${prefix}，选出 ${tokens[k]}`,`${phase(k)}, input ${prefix}, choose ${tokens[k]}`));
        }
      });
      const explanation = active === 1
        ? tr('读入提示词 I，用最后一个位置的分布选出 like。下一步才能把 like 作为输入。','Read the prompt “I” and choose “like” from the last position’s distribution. The next step takes “like” as input.')
        : tr(`先把上一步选出的 ${input} 接到前缀末尾，再用末位的分布选出「${chosen}」。`,`Append “${input}” from the previous step to the prefix. Then use the last position’s distribution to choose “${chosen}”.`);
      const total = enabled ? '1 + 1 + 1 = 3' : '1 + 2 + 3 = 6';
      root.querySelector('.tc-explain').innerHTML = `<strong>${phase(active)}</strong> ${explanation}`;
      root.querySelector('.tc-count').innerHTML = tr(
        `本步每层要计算 ${computed} 个位置的 K/V，复用 ${reused} 个位置的缓存。三步共计算 <b>${total}</b> 个位置的 K/V。末位的注意力仍要读取整个前缀的 K/V。`,
        `Each layer computes K/V for ${computed} ${computed === 1 ? "position" : "positions"} this step and reuses ${reused} from cache. Over three steps, it computes K/V for <b>${total}</b> positions in all. The last query still attends to the full prefix.`);
    }
    root.querySelectorAll('[data-step]').forEach(b => b.addEventListener('click', () => {
      active = +b.dataset.step;
      update();
    }));
    cache.addEventListener('click', () => {
      cache.setAttribute('aria-checked', String(cache.getAttribute('aria-checked') !== 'true'));
      update();
    });
    update();
  };
})();


// classic
;(() => {
  'use strict';
  let seq = 0;
  const c = { mint:'#8ce5ca', gold:'#ffd477', rose:'#ffa3bd', blue:'#9ecfff', lilac:'#c6afff',
    text:'#f0efff', line:'#bebcdd', panel:'#242343', rail:'#9692bb', muted:'#bebcdd' };
  const source = ['I','like','tea'];
  const range = n => Array.from({length:n}, (_,i) => i);
  const text = (x, y, str, color=c.text, size=16, w=600, anchor='middle') =>
    `<text x="${x}" y="${y}" dy=".34em" fill="${color}" font-size="${size}" font-weight="${w}" text-anchor="${anchor}">${str}</text>`;
  const rect = (x,y,w,h,fill,stroke,r=7,more='') =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" rx="${r}" ${more}/>`;
  const path = (d,stroke,width=1.6,more='') =>
    `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${width}" stroke-linejoin="round" stroke-linecap="round" ${more}/>`;
  const circle = (x,y,r,fill) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`;
  const triangle = (x,y,dir,color,size=4) =>
    `<path d="M0 0L${-size} ${-size*1.8}H${size}Z" fill="${color}" transform="translate(${x} ${y}) rotate(${dir})"/>`;

  figures.mountClassic = (host,lang=0) => {
    const t = (zh,en) => lang === 1 ? en : zh;
    // The English diagram uses numbered target symbols. Chinese corpus in the book.
    const input = ['BOS',t('我','Y₁'),t('喜欢','Y₂')], target = [t('我','Y₁'),t('喜欢','Y₂'),t('茶','Y₃')];
    const uid = 'tcclassic' + (++seq);
    const root = document.createElement('div');
    root.className = 'tcclassic';
    root.lang = t('zh-CN','en');
    const stages = [
      [t('源序列','Source tokens'),c.mint,t('把原句分成词元。这里把 I、like、tea 各当作一个词元，便于追踪每个位置。','For this example, treat I, like and tea as separate tokens. Each starts with its own vector.')],
      [t('词嵌入与位置','Position signals'),c.lilac,t('两端都把缩放后的词嵌入与正弦、余弦位置编码相加，让模型区分相同词元在句中的不同位置。','Both sides add sine and cosine position signals to scaled token embeddings. This distinguishes repeated tokens at different positions.')],
      [t('双向自注意力','Encoder attention'),c.mint,t('每个位置都能读取整个源句。比如 like 可以同时参考左边的 I 和右边的 tea。','Each source position can read every source token. The word like can use both I on its left and tea on its right.')],
      [t('残差与归一化','Post-norm'),c.blue,t('旁路保留输入 x。原版先把它与子层输出相加，再做层归一化。训练时，子层输出在相加前还会经过 dropout。','The bypass carries x. Each sublayer adds its output to x before layer normalization. During training, dropout precedes the addition.')],
      [t('逐位置前馈网络','Feed-forward network'),c.lilac,t('同一层的每个位置单独使用同一组参数，依次经过线性变换、ReLU 和第二次线性变换。','Within a layer, every position independently uses the same two linear maps, with a ReLU between them.')],
      [t('目标序列右移','Shifted targets'),c.gold,t('训练时在开头放入起始符 BOS。输入「BOS、我、喜欢」分别预测「我、喜欢、茶」。生成时只能使用已生成的前缀。','At training time, BOS starts the sequence. BOS, Y₁ and Y₂ predict Y₁, Y₂ and Y₃ respectively. At inference, the prefix grows one token at a time.')],
      [t('因果自注意力','Causal attention'),c.gold,t('每个位置只能读取右移后序列的当前位置及之前的词元。预测「喜欢」时能看到 BOS 和「我」。','Each position sees the shifted input up to itself. To predict Y₂, the decoder can read BOS and Y₁.')],
      [t('交叉注意力','Cross-attention'),c.rose,t('解码器从自身状态得到 Q。六层解码器都读取同一份编码器最终输出，各用自己的投影生成 K 和 V。','Each decoder layer forms Q from its own states. All six read the same final encoder output, each with its own projections for K and V.')],
      [t('词表预测','Vocabulary scores'),c.blue,t('线性层把解码器输出映射到词表，得到 logits。Softmax 将这些分数转成下一个词元的概率。图中是训练目标。','The linear map produces a logit for each vocabulary entry. Softmax turns those scores into next-token probabilities. The row below shows training targets.')]
    ];
    let step=7, query=1;
    const node = (i,body) => `<g class="tccl-node" role="button" tabindex="0" data-step="${i}" aria-label="${stages[i][0]}">${body}</g>`;
    const diagram = small => {
      const W=small?366:760, left=small?81:166, right=W-left, bw=small?128:242;
      const font=small?14.7:17, normFont=small?13.5:15, layerW=small?158:304;
      const mid=W/2, line=c.line;
      const down = (x,y,end,color=line) => path(`M${x} ${y}V${end-5}`,color,1.8)+triangle(x,end,0,color);
      const names = (zh,en,s) => t(zh,small ? s : en);
      const mod = (x,y,h,i,label,sub) => {
        const color=stages[i][1];
        let forms=rect(x-bw/2,y,bw,h,color,color,7,'fill-opacity=".095" class="tccl-box"');
        if (sub) forms += text(x,y+h/2-9,label,color,font,650)+text(x,y+h/2+10,sub,c.text,small?13:14.5,500);
        else forms += text(x,y+h/2,label,i===3?c.text:color,i===3?normFont:font,620);
        return node(i,forms);
      };
      const chips = (x,y,i,arr,heading) => {
        const color = stages[i][1], dist = small?50:80;
        return node(i,text(x,y-27,heading,color,small?14:16,700)+arr.map((s,j)=>{
          const a=x+(j-1)*dist;
          return rect(a-dist/2+3,y-14,dist-6,29,color,color,6,'fill-opacity=".12" class="tccl-box"')+
            text(a,y,s,c.text,small?14:16,600);
        }).join(''));
      };
      const layer = (x,sourceSide) => {
        const color=sourceSide?c.mint:c.gold, side=sourceSide?-1:1;
        const end=sourceSide?397:513;
        const heading=sourceSide?t('编码器','Encoder'):t('解码器','Decoder');
        const labelX=x+side*(small?40:85);
        let s=rect(x-layerW/2,148,layerW,end-148,'none','#9692bb',14,'stroke-dasharray="5 4" stroke-width="1.4"');
        s+=rect(labelX-(small?37:62),136,small?74:124,24,c.panel,'none');
        s+=text(labelX,148,heading,color,small?13.5:16,700);
        const countX = x-side*(small?37:89);
        s+=rect(countX-(small?26:38),136,small?52:76,24,c.panel,'none');
        s+=text(countX,148,'N = 6',c.muted,small?13:15,600);
        s+=down(x,119,180);
        const loops = sourceSide ? [2,4] : [6,7,4];
        loops.forEach((id,j)=>{
          const y=180+j*116, bypass=x+side*(bw/2+(small?8:18));
          const label=id===2?names('双向多头自注意力','Bidirectional self-attention','Self-attention'):
            id===6?names('因果多头自注意力','Causal self-attention','Causal self-attn'):
            id===7?names('多头交叉注意力','Cross-attention','Cross-attn'):
            names('逐位置前馈网络','Position-wise FFN','FFN');
          const norm = names('相加与层归一化','Add &amp; LayerNorm','Add &amp; Norm');
          let rail=path(`M${x} ${y-13} H${bypass-side*5}q${side*5} 0 ${side*5} 5 V${y+69}q0 5 ${-side*5} 5 H${x+side*(bw/2+5)}`,c.rail,1.6);
          rail+=triangle(x+side*bw/2,y+74,side*90,c.line,small?3:4);
          rail+=circle(x,y-13,2.75,c.line);
          s+='<g class="tccl-rail">'+rail+'</g>';
          s+=mod(x,y,42,id,label)+down(x,y+42,y+60)+mod(x,y+60,28,3,norm);
          if(j<loops.length-1) s+=down(x,y+88,y+116,id===6?c.gold:line);
          if(id===6) s+=text(x-15,y+102,'Q',c.gold,small?14:16,700);
        });
        return s;
      };
      const embedding=names('词嵌入 + 位置编码','Embedding + position','Embed + pos.');
      let s = chips(left,36,0,source,t('源句','Source'))+chips(right,36,5,input,t('目标句右移一位','Target shifted right'));
      for (const x of [left,right]) s+=down(x,51,76)+mod(x,76,43,1,embedding);
      s+=layer(left,true)+layer(right,false);
      if (!small) {
        s+=text(mid,197,t('多头注意力','Attention'),c.muted,14,600);
        s+=text(mid,218,t('每个模块 8 头','8 heads each'),c.muted,14,500);
      }
      const srcEdge=left+bw/2, dstEdge=right-bw/2;
      const wire=path(`M${srcEdge} 453 H${mid-9} q9 0 9 -9 V326 q0 -9 9 -9 H${dstEdge-6}`,c.mint,2.6)+triangle(dstEdge,317,-90,c.mint,5);
      const kv=text(small?mid:mid+38,302,'K, V',c.mint,small?14:17,700);
      s+=down(left,384,426,c.mint);
      s+=node(7, rect(left-bw/2,426,bw,54,c.mint,c.mint,8,'class="tccl-box" fill-opacity=".1"')+
        text(left,442,names('编码器最终输出','Final encoder output','Encoder output'),c.mint,small?14:17,650)+
        [0,1,2].map((idx)=>{
          const offset=small?39:61, x=left+(idx-1)*offset;
          return range(5).map(j=>rect(x+(j-2)*(small?6:9)-(small?2.4:3.7),458,small?4.8:7.4,11,c.mint,'none',1.2,`opacity="${[.94,.45,.72,.28,.62][(idx*2+j)%5]}"`)).join('');
        }).join('')+wire+kv);
      s+=down(right,500,540);
      const proj=names('线性映射 → logits','Linear map → logits','Linear → logits');
      s+=mod(right,540,54,8,proj,t('Softmax → 概率','Softmax → p'));
      s+=path(`M${right-bw/2} 608h${bw}`,'#9692bb',1.2,'stroke-dasharray="3 4"')+
        node(8, text(right,625,t('各位置的训练目标','Training targets'),c.blue,small?13.5:15,550)+
          text(right,650,t('我　 喜欢　 茶','Y₁     Y₂     Y₃'),c.text,small?16:19,700));
      if (small) {
        const line1=t('每层解码器都','Every decoder');
        const line2=t('读取这份输出','layer reads this');
        s+=text(left,506,line1,c.mint,14,500)+text(left,526,line2,c.mint,14,500);
        s+=path(`M${left-57} 552h114`,'#59577b',1);
        s+=text(left,577,t('三种注意力均','Each of the three'),c.muted,14,500)+text(left,597,t('使用 8 个头','uses 8 heads'),c.muted,14,500);
      }
      return `<svg class="tccl-${small?'narrow':'wide'}" viewBox="0 0 ${W} 675" role="group" aria-label="${t('原版 Transformer 的数据流，从上往下读','Original Transformer, read from top to bottom')}">${s}</svg>`;
    };
    const models = [
      [t('仅编码器','Encoder only'),c.mint,'BERT',t('词性标注','Part-of-speech tagging'),t('每个位置都能读完整句。','Each position can read the whole sentence.')],
      [t('编码器与解码器','Encoder–decoder'),c.rose,'T5',t('翻译','Translation'),t('解码器读取整个源句和目标前缀。','The decoder reads the full source and the target prefix.')],
      [t('仅解码器','Decoder only'),c.gold,'GPT',t('文本续写','Text completion'),t('只能读取同一序列中当前位置及其左侧的词元。','Each position sees itself and earlier tokens in one stream.')]
    ];
    const comparison = (m) => {
      const color=models[m][1], both=m===1, center=184, width=368;
      let s='';
      const inputs=(x,dist,arr,causal,fromSource) => {
        const visible = causal ? query+1 : 3;
        const accent = fromSource||!causal?c.mint:c.gold;
        const label=fromSource?t('源句编码','Source states'):both?t('右移的目标句','Shifted target'):causal?t('因果自注意力','Causal self-attention'):t('双向自注意力','Bidirectional self-attention');
        s+=text(x,12,label,accent,14.5,600);
        arr.forEach((tok,i)=>{
          const pos=x+(i-1)*dist, shown=i<visible, active=i===query&&!fromSource;
          const fill=active?accent:shown?accent:'none';
          const stroke=shown?accent:c.rail;
          s+=rect(pos-dist/2+3,29,dist-6,31,fill,stroke,6,active?'':shown?'fill-opacity=".12"':'stroke-dasharray="3 3"');
          s+=text(pos,44,tok,active?c.panel:shown?c.text:'#9692bb',15,600);
          if(shown) {
            const tx=center+(both?(fromSource?-38:38):0)+(i-1)*(both?19:33);
            s+=path(`M${pos} 61 C${pos} 80 ${tx} 74 ${tx} 93`,accent,1.8)+triangle(tx,98,0,accent,3.6);
          }
        });
      };
      if(both) inputs(88,54,source,false,true);
      inputs(both?280:center,both?54:78,both?input:source,m!==0,false);
      const result=m===0?t(`「${source[query]}」的上下文表示`,`Contextual vector for “${source[query]}”`):
        m===1?t(`预测「${target[query]}」`,`Predict “${target[query]}”`):
        t(`续写示例：${['like','tea','.'][query]}`,`Possible next token · ${['like','tea','.'][query]}`);
      const outW=m===0?244:210;
      s+=rect(center-outW/2,99,outW,34,color,color,7,'fill-opacity=".11"')+text(center,116,result,color,15.5,650);
      return `<svg viewBox="0 0 ${width} 138" aria-label="${result}" role="img">${s}</svg>`;
    };
    const control=(key,display,aria) => `<button type="button" class="tccl-control" data-${key} ${aria?'aria-label="'+aria+'"':''}>${display}</button>`;
    const chevron=d=>`<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">${path(d?'M6 3L12 9L6 15':'M12 3L6 9L12 15','currentColor',2)}</svg>`;
    root.innerHTML=`
      <div class="tccl-top">
        <div class="tccl-switch" role="group" aria-label="${t('架构视图','Architecture view')}">
          ${control('mode="0" aria-controls="'+uid+'-original"',t('原版架构 · 2017','Original · 2017'))}
          ${control('mode="1" aria-controls="'+uid+'-compare"',t('三种架构对比','Compare designs'))}
        </div>
        <div class="tccl-tip"></div>
      </div>
      <div class="n9-note padded">${t('全图展示三个目标输入。下方的可见范围表默认只取前两个。','The full diagram shows three target inputs. Y₁, Y₂ and Y₃ stand for the three translated words in order. The visibility tables below start with two target inputs.')}</div>
      <div id="${uid}-original" class="tccl-original">
        <div class="tccl-diagram">${diagram(false)}${diagram(true)}</div>
        <div class="tccl-note">
          <div class="tccl-notehead">
            ${control('by="-1"',chevron(0),t('上一步','Previous step'))}
            <div class="tccl-headline"><span></span><strong></strong></div>
            ${control('by="1"',chevron(1),t('下一步','Next step'))}
          </div>
          <div class="tccl-caption" aria-live="polite" aria-atomic="true"></div>
        </div>
      </div>
      <div id="${uid}-compare" class="tccl-compare" hidden>
        <div class="tccl-query">
          <span>${t('选择查询位置','Query position')}</span>
          <div class="tccl-switch" role="group" aria-label="${t('查询位置','Query position')}">
          ${range(3).map(i=>control(`query="${i}"`,i+1)).join('')}
          </div>
        </div>
        <div class="tccl-rows">${models.map(([name,color,example,task,mask])=>
          `<div class="tccl-row"><div class="tccl-summary"><strong style="color:${color}">${name}</strong>
          <div>${example} · ${task}</div><span>${mask}</span></div><div class="tccl-visual"></div></div>`).join('')}</div>
        <div class="tccl-legend">${t('实心框表示查询位置，虚线框表示不可见的位置。箭头只表示信息可以流动，不表示权重大小。','Solid fill marks the query. Dashed borders mark hidden tokens. Arrows show allowed information flow, independent of attention weights.')}</div>
      </div>`;
    const $=s=>root.querySelector(s);
    const press=(key,val)=>root.querySelectorAll('[data-'+key+']').forEach(el=>el.setAttribute('aria-pressed',+el.dataset[key]===val));
    const setMode=val=>{
      press('mode',val);
      $('.tccl-original').hidden=val===1;
      $('.tccl-compare').hidden=val===0;
      $('.tccl-tip').textContent=val?t('切换位置，观察可见范围','Change position to trace visibility'):
        t('自上而下读，点选模块查看说明','Read downwards. Select any module.');
    };
    const select=i=>{
      step=(i+stages.length)%stages.length;
      const [title,color,caption]=stages[step];
      press('step',step);
      root.classList.toggle('tccl-residual',step===3);
      $('.tccl-note').style.setProperty('--tccl-accent',color);
      $('.tccl-headline span').textContent=`${step+1} / ${stages.length}`;
      $('.tccl-headline strong').textContent=title;
      $('.tccl-caption').textContent=caption;
    };
    const setQuery=i=>{
      query=i;
      press('query',query);
      root.querySelectorAll('.tccl-visual').forEach((div,m)=>div.innerHTML=comparison(m));
    };
    root.addEventListener('click',e=>{
      const hit=e.target.closest('[data-step],.tccl-control');
      if(!hit) return;
      const d=hit.dataset;
      if(d.step!=null) select(+d.step);
      if(d.mode!=null) setMode(+d.mode);
      if(d.by!=null) select(step+(+d.by));
      if(d.query!=null) setQuery(+d.query);
    });
    root.addEventListener('keydown',e=>{
      if(e.target.matches('[data-step]') && (e.key==='Enter'||e.key===' ')){
        e.preventDefault(); select(+e.target.dataset.step);
      }
    });
    setMode(0); select(step); setQuery(query);
    host.replaceChildren(root);
  };
})();


// modern
(() => {
  'use strict';
  const ink='#f0efff', muted='#bebcdd', lilac='#c6afff', mint='#8ce5ca',
        gold='#ffd477', pink='#ffa3bd', blue='#9ecfff', edge='#59577b', bg='#242343';
  const seq=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('');
  const rect=(x,y,w,h,fill,stroke='none',r=6,extra='')=>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}" ${extra}/>`;
  const label=(x,y,s,c=ink,size=14,weight=500,anchor='middle',mono=false)=>
    `<text x="${x}" y="${y}" fill="${c}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}"${mono?' class="tcm-mono"':''}>${s}</text>`;
  const path=(d,c=muted,w=1.5,attr='')=>
    `<path d="${d}" stroke="${c}" stroke-width="${w}" stroke-linejoin="round" stroke-linecap="round" fill="none" ${attr}/>`;
  const tip=(x,y,d='v',c=muted)=>`<path fill="${c}" d="M${x} ${y}${d==='v'?'l-4 -7h8Z':d==='r'?'l-7 -4v8Z':'l7 -4v8Z'}"/>`;
  const down=(x,y,z,c)=>path(`M${x} ${y}V${z-3}`,c)+tip(x,z,'v',c);
  const right=(x,y,z,c)=>path(`M${x} ${y}H${z-3}`,c)+tip(z,y,'r',c);
  function node(x,y,w,h,s,c=muted,n=14) {
    return rect(x,y,w,h,c+'12',c+'9c')+label(x+w/2,y+h/2+5,s,c,n,600);
  }
  function cells(x,y,h,w,dx,dy,c,act=-1){
    return seq(h,i=>seq(w,j=>rect(x+j*dx,y+i*dy,dx-2,dy-2,
      c+(act===-1||act===i?'bd':'32'),'none',Math.min(2,dx/4))));
  }

  figures.mountModern=(host,lang)=>{
    const t=(zh,en)=>lang?en:zh;
    const X='1×3×8', ids='1×3', logits='1×3×11';
    const rms=t('每个位置各自计算 8 个分量的均方根，归一化后再乘以可学习的缩放向量。','At each position, normalize eight features by their root mean square, then apply a learned scale.');
    const entries=[
      [t('输入词元','Input tokens'),t('文本','Text'),ids,
        t('把示例短句分成 3 个词元。每个词元对应词表中的一个整数编号。','The example tokenizer splits this phrase into three tokens. Each token has an integer ID in the vocabulary.'),gold],
      [t('词元嵌入','Token embedding'),ids,X,
        t('按编号从 11 行嵌入表中取出 3 行，每行包含 8 个特征。','Gather three rows from the 11-row embedding table by ID. Each row contains eight features.'),blue],
      [t('注意力前的 RMSNorm','RMSNorm before attention'),X,X,
        t('注意力分支先做归一化。原输入沿残差路径保留，稍后与注意力输出相加。','Normalize each token before attention. The residual path carries the original input to the addition.'),lilac],
      [t('因果多头自注意力','Causal self-attention'),X,X,
        t('每个头有 4 个特征。RoPE 按位置旋转 Q 和 K，因果掩码让每个位置只能看到自己和前文。','Each head has four features. RoPE rotates Q and K by position. The causal mask allows each token to see itself and earlier tokens.'),mint],
      [t('第一次残差相加','First residual addition'),X+' + '+X,X,
        t('注意力输出与本层原输入逐元素相加。结果同时送往下一条残差路径和前馈分支。','Add the attention update to the block input element by element. This result feeds both the next residual path and the feed-forward branch.'),gold],
      [t('前馈前的 RMSNorm','RMSNorm before the FFN'),X,X,
        t('前馈分支对相加后的向量做归一化。这一步使用另一组可学习的缩放参数。','Normalize the updated vectors before the feed-forward network. This second normalization has its own learned scale.'),lilac],
      [t('SwiGLU 前馈网络','SwiGLU feed-forward network'),X,X,
        t('同一位置的输入分成两路。一路经 SiLU 生成门值，和另一路逐元素相乘后再投影回 8 维。','Two projections act on each token separately. The SiLU gate multiplies the other branch element by element. A final projection restores width 8.'),pink],
      [t('第二次残差相加','Second residual addition'),X+' + '+X,X,
        t('把前馈输出加到第一次相加的结果上。第 1 层的输出是第 2 层的输入，两层权重各自独立。','Add the feed-forward update to the first sum. Block 1 passes its output to block 2, which uses its own weights.'),gold],
      [t('最终 RMSNorm','Final RMSNorm'),X,X,rms,lilac],
      [t('词表投影','Vocabulary projection'),X,logits,
        t('输出层把每个位置的 8 维向量变成 11 个词元分数（logits）。生成时只需读取最后一个位置。','The output layer maps eight features to 11 vocabulary scores (logits) at each position. Generation uses only the final row.'),blue],
      [t('选择下一个词元','Choose the next token'),logits,'1×1',
        t('示例采用贪心解码，选择末行分数最高的词元「.」。把编号 4 追加到输入，下一轮长度变为 4。','This greedy example picks the highest-scoring token in the last row, “.”. Append ID 4 to the prefix. The next input has length 4.'),gold]
    ];
    const menu=[
      '',t('词元嵌入','Embedding'),'RMSNorm',t('因果多头注意力','Causal MHA'),
      t('残差相加','Residual add'),'RMSNorm',t('前馈网络','FFN')+' · SwiGLU',
      t('残差相加','Residual add'),t('最终 RMSNorm','Final RMSNorm'),t('词表投影','LM head')+' · logits',
      t('选择下一词元','Next token')
    ];
    const ys=[7,59,159,208,262,320,369,423,485,535,585], hs=[36,36,34,40,34,34,40,34,34,34,40];
    let current=3;
    const center=174;
    const token=(x,y,s,w,c)=>node(x,y,w,24,s,c,14);
    function stage(i){
      const [name,,out,,c]=entries[i], y=ys[i], h=hs[i], by=y+h/2+5;
      const add=[4,7].includes(i),more=[3,6].includes(i);
      let body='';
      if(i===0){
        body=token(61,13,'I',28,gold)+token(96,13,'like',49,gold)+token(152,13,'tea',46,gold)
          +label(285,by,'[1, 2, 3]',gold,13,600,'end',true);
      }else{
        if(add)body+=path(`M64 ${by-5}h13m-6.5 -6.5v13`,gold,1.8);
        body+=label(add?88:63,by,menu[i],ink,14.6,600,'start');
        if(i===10) body+=label(247,by,t('编号 4','ID 4'),gold,14,650,'end')+token(256,y+8,'.',29,gold);
        else if(more){
          body+=label(266,by,i===3?'RoPE':'8→16→8',c,i===3?13.5:12.6,600,'end',true)
            +path(`M280 ${by-10}l5 5 -5 5`,c,1.8);
        }else body+=label(285,by,out,c,13.5,600,'end',true);
      }
      return `<g class="tcm-stage" tabindex="0" role="button" aria-label="${name}, ${out}" aria-pressed="${current===i}" data-step="${i}" style="--accent:${c}">
        ${rect(50,y,248,h,bg)}${rect(50,y,248,h,c+'0f',c+'8a',6,'class="tcm-face"')}${body}</g>`;
    }
    function map(){
      const bypass=(top,end)=>path(`M174 ${top}H310q8 0 8 8V${end-8}q0 8 -8 8h-8`,gold,1.6)
        +tip(298,end,'l',gold)+`<circle cx="174" cy="${top}" r="3" fill="${gold}"/>`
        +tip(318,(top+end)/2,'v',gold);
      return `<svg class="tcm-map" viewBox="0 0 351 634" role="group" aria-label="${t('解码器架构，选择步骤查看细节','Decoder architecture. Select any step for details.')}">
        ${rect(33,110,308,358,'#302e51',edge,12)}
        ${label(50,132,t('解码层 × 2','Decoder block × 2'),lilac,14,700,'start')}
        ${label(326,132,t('两层权重独立','Separate weights'),muted,12.5,500,'end')}
        ${ys.map((y,i)=>i===0?'':i===2?down(center,95,110)+down(center,139,159):
          down(center,ys[i-1]+hs[i-1],y)).join('')}
        ${bypass(147,279)}${bypass(307,440)}
        ${path('M50 605H23q-9 0 -9 -9V34q0 -9 9 -9H46',mint,1.5,'stroke-dasharray="5 5"')}${tip(50,25,'r',mint)}
        <g transform="translate(14 313) rotate(-90)">${rect(-61,-10,122,20,bg)}${label(0,5,t('追加新词元','Append token'),mint,13.5,600)}</g>
        ${entries.map((_,i)=>stage(i)).join('')}</svg>`;
    }
    function attention(){
      const xs=[54,160,266];
      return node(36,3,248,30,t('线性投影 → 分成 2 个头','Linear projections → 2 heads'),lilac)
        +path('M54 48V45H266V48')+path('M160 33V45')
        +xs.map((x,i)=>{
          const color=i===2?blue:mint;
          return down(x,45,59)+rect(x-44,59,88,55,color+'12',color+'9c')
            +label(x,81,['Q','K','V'][i],color,16,650)
            +label(x,101,'1×2×3×4',muted,13.5,500,'middle',true);
        }).join('')
        +xs.slice(0,2).map(x=>down(x,114,128)+node(x-44,128,88,27,'RoPE',lilac)+down(x,155,170)).join('')
        +node(10,170,194,32,'Q′ K′ᵀ / √4',mint,16)+down(107,202,218)
        +rect(10,218,194,51,mint+'12',mint+'9c')
        +seq(3,i=>seq(3,j=>rect(20+j*11,228+i*11,9,9,i>=j?mint+'b8':edge,'none',1.5)))
        +label(125,239,t('因果掩码','Causal mask'),mint,14,600)
        +label(125,256,'+ softmax',mint,13,600)
        +down(107,269,300)+label(119,289,'1×2×3×3',muted,12.5,500,'start',true)
        +path('M266 114V276q0 8 -8 8H233q-8 0 -8 8V296',blue)+tip(225,300,'v',blue)
        +label(251,190,'V',blue,16,650)
        +node(36,300,248,30,t('按权重汇总 V · 1×2×3×4','Weighted V · 1×2×3×4'),blue)
        +down(160,330,345)
        +node(10,345,300,33,t('拼接两头 → 输出投影 · 1×3×8','Join heads → project · 1×3×8'),mint);
    }
    function swiglu(){
      return node(75,12,170,34,t('输入 · 1×3×8','Input · 1×3×8'),lilac)
        +path('M160 46V62M80 62H240')+down(80,62,78)+down(240,62,78)
        +node(8,78,144,36,'W_gate · 8×16',pink)+node(168,78,144,36,'W_up · 8×16',blue)
        +down(80,114,131)+node(8,131,144,34,'SiLU',pink)
        +down(80,165,198)+down(240,114,198)
        +cells(17,200,3,16,8,8,pink)+cells(177,200,3,16,8,8,blue)
        +path('M80 223V255H140',pink)+tip(143,255,'r',pink)
        +path('M240 223V255H180',blue)+tip(177,255,'l',blue)
        +`<circle cx="160" cy="255" r="16" stroke="${gold}" fill="none"/><circle cx="160" cy="255" r="3.6" fill="${gold}"/>`
        +label(160,185,'1×3×16',muted,13,500,'middle',true)
        +down(160,271,304)+label(174,291,'1×3×16',muted,13,500,'start',true)
        +node(72,304,176,32,'W_down · 16×8',pink)
        +down(160,336,350)+cells(113,352,3,8,12,9,pink);
    }
    function lookup(){
      const tokens=['I','like','tea'];
      let g=label(49,25,t('词元','Token'),gold,14,600)+label(138,25,'ID',gold,14,600)
        +label(246,25,t('嵌入表','Embeddings'),blue,14,600);
      for(let j=0;j<11;j++){
        const active=j>0&&j<4,y=44+25*j;
        g+=label(138,y+13,j,active?gold:muted,14,550,'middle',true);
        if(active) g+=token(15,y-4,tokens[j-1],68,gold)+right(84,y+8,119,gold)+right(154,y+8,182,blue);
        g+=cells(188,y,1,8,15,18,blue,active?-1:1);
      }
      return g+label(250,337,'11 × 8',blue,14,600,'middle',true)
        +label(160,370,t('取编号为 1、2、3 的三行','Select rows 1, 2 and 3'),muted);
    }
    function norm(){
      return label(160,34,t('逐个词元归一化','Normalize one token at a time'),lilac,16,650)
        +seq(3,i=>label(34,87+45*i,['I','like','tea'][i],muted)+cells(66,67+i*45,1,8,30,30,lilac,i===2?-1:1))
        +down(183,191,217)+node(18,217,284,43,'y = g ⊙ x / √(mean(x²) + ε)',lilac,16)
        +down(183,260,285)+label(34,306,'tea',lilac)+cells(66,285,1,8,30,30,lilac)
        +label(160,353,t('g 为 8 维可学习的缩放向量','g is a learned 8-element scale'),muted);
    }
    function add(i){
      return label(160,37,t('两路形状相同','Matching shapes'),gold,16,650)
        +label(76,83,i===4?t('层输入','Block input'):t('第一次相加','First sum'),muted)
        +label(244,83,i===4?t('注意力输出','Attention output'):t('前馈输出','FFN output'),muted)
        +cells(17,100,3,8,15,15,gold)+cells(185,100,3,8,15,15,i===4?mint:pink)
        +path('M76 147V198H137',gold)+tip(140,198,'r',gold)+path('M244 147V198H182')+tip(180,198,'l')
        +`<circle cx="160" cy="198" r="18" stroke="${gold}" fill="none"/>`+path('M152 198H168M160 190V206',gold,2)
        +down(160,216,255)+cells(81,255,3,8,20,20,gold)
        +label(160,349,t('逐元素相加 · 1×3×8','Elementwise sum · 1×3×8'),gold,15,600);
    }
    function head(){
      return label(78,42,t('最终隐藏状态','Hidden states'),lilac,15,600)+label(241,42,t('输出权重','Output weights'),blue,15,600)
        +cells(17,104,3,8,15,14,lilac)+cells(177,79,8,11,12,12,blue)+label(156,132,'×',ink,24)
        +label(78,198,'3 × 8',lilac,14,600,'middle',true)+label(242,198,'8 × 11',blue,14,600,'middle',true)
        +down(160,208,235)
        +cells(66,240,3,11,20,20,blue,2)
        +seq(3,i=>label(36,254+i*20,['I','like','tea'][i],i===2?blue:muted,14))
        +label(160,325,t('末行预测后续词元','The last row predicts what comes next'),blue,14,600)
        +label(160,360,t('图中省略批次维','Batch dimension omitted'),muted,13);
    }
    function pick(){
      const raw=traces.records[0].logits[2], lo=Math.min(...raw);
      const scores=raw.map(x=>113*(x-lo)/(Math.max(...raw)-lo));
      return label(160,30,t('末行 logits 减最小值','Last-row logits minus minimum'),muted,15,600)
        +seq(11,j=>'<g><title>ID '+j+' · '+raw[j].toFixed(4)+'</title>'+rect(19+26*j,170-scores[j],20,scores[j],j===4?gold:blue+'9e','none',3)+'</g>'
          +label(29+26*j,190,j,j===4?gold:muted,13,500,'middle',true))
        +down(133,196,220,gold)+node(62,220,196,36,'argmax → ID 4',gold,15)
        +down(160,256,285,mint)
        +['I','like','tea','.'].map((s,j)=>token(32+66*j,286,s,58,j===3?gold:mint)).join('')
        +label(160,351,'[1, 2, 3, 4]  ·  T = 4',mint,15,600,'middle',true);
    }
    function explain(){
      const [title,from,to,desc,c]=entries[current];
      const drawing=[lookup,lookup,norm,attention,add,norm,swiglu,add,norm,head,pick][current];
      host.querySelector('.tcm-count').textContent=String(current+1).padStart(2,'0')+' / 11';
      host.querySelectorAll('.tcm-stage').forEach(el=>el.setAttribute('aria-pressed',Number(el.dataset.step)===current));
      host.querySelector('.tcm-content').innerHTML=`
        <div class="tcm-name" style="color:${c}">${title}</div>
        <div class="tcm-shape">${from} <span style="color:${c}">→</span> ${to}</div>
        <div class="tcm-desc">${desc}</div>
        <div class="tcm-contrast">${t('形状对照','Random shape check')} · ${[
          t('相同编号','Same IDs'),t('加可学习的位置向量','Add learned positions'),
          'LayerNorm',t('两头，有偏置，无旋转','Two heads, bias, no rotation'),
          t('同形相加','Same addition'),'LayerNorm','8 → 32 → GELU → 8',
          t('同形相加','Same addition'),'LayerNorm','1×3×11',
          t('随机权重，无法复现实测概率','Random weights cannot verify the measured probabilities')
        ][current]}</div>
        <svg class="tcm-zoom" viewBox="0 0 320 384" role="img" aria-label="${title}">${drawing(current)}</svg>`;
      host.querySelector('.tcm-prev').disabled=current===0;
      host.querySelector('.tcm-next').disabled=current===entries.length-1;
    }
    const box=document.createElement('div');
    box.className='tcmodern';
    box.lang=lang?'en':'zh-CN';
    box.innerHTML=`<div class="tcm-body">
      <div class="tcm-left">${map()}</div>
      <div class="tcm-right">
        <div class="tcm-controls">
          <button type="button" class="tcm-return">${t('返回全图','Back to map')}</button>
          <div class="tcm-count tcm-mono"></div>
          <button type="button" class="tcm-prev" aria-label="${t('上一步','Previous step')}">←</button>
          <button type="button" class="tcm-next" aria-label="${t('下一步','Next step')}">→</button>
        </div>
        <div class="tcm-content" aria-live="polite" aria-atomic="true"></div>
      </div></div>`;
    host.replaceChildren(box);
    const panel=box.querySelector('.tcm-right'), back=box.querySelector('.tcm-return');
    function activate(el){
      current=Number(el.dataset.step);
      explain();
      if(back.offsetWidth){
        back.focus({preventScroll:true});
        panel.scrollIntoView({block:'start',behavior:'instant'});
      }
    }
    box.querySelectorAll('.tcm-stage').forEach(el=>{
      el.addEventListener('click',()=>activate(el));
      el.addEventListener('keydown',e=>{
        if(e.key==='Enter'||e.key===' '){e.preventDefault();activate(el);}
      });
    });
    box.querySelector('.tcm-prev').onclick=()=>{if(current>0){current--;explain();}};
    box.querySelector('.tcm-next').onclick=()=>{if(current<entries.length-1){current++;explain();}};
    back.onclick=()=>{
      const focus=box.querySelector('[aria-pressed="true"]');
      focus.focus({preventScroll:true});
      focus.scrollIntoView({block:'center',behavior:'instant'});
    };
    explain();
  };
})();

// Custom data views. The softmax, row weighting and additions below consume only
// the approved traces. Switching languages does not alter the calculation.
function probabilities(scores){
  const peak=Math.max(...scores);
  const x=scores.map(v=>Math.exp(v-peak)),total=x.reduce((a,b)=>a+b,0);
  return x.map(v=>v/total);
}
const fmt=(x,n=4)=>x.toFixed(n).replace(/^-0\.0+$/,s=>s.slice(1)).replace('-','−');
const button=(k,i,label,selected,cls='',extra='')=>
  `<button type="button" class="${cls}" data-set12="${k}" data-index="${i}" aria-pressed="${selected}" ${extra}>${label}</button>`;
const defaults={who:0,coord:0,layer:0,head:0,row:2,masked:1,ch:2,resLayer:0,vcoord:0,span:0,kv:1,demo:0,target:1};
const state={...defaults};

window.mountNine=function(nodes,language){
  if(!nodes || nodes.length!==9 || nodes.some(n=>!n))return;
  const en=Number(language==='en'),t=(zh,eng)=>en?eng:zh;
  const options=(field,title,labels)=>
    `<div class="n9-choice" role="group" aria-label="${title}"><span>${title}</span><div>${labels.map((label,i)=>button(field,i,label,state[field]===i)).join('')}</div></div>`;
  const first=()=>options('who',t('首词','First token'),['I','We']);
  const controls=(...items)=>`<div class="n9-bar">${items.join('')}</div>`;
  const note=s=>`<div class="n9-note">${s}</div>`;
  const meta=[
    t('实测 · 两次前向','Measured · Two forward passes'),
    t('时序 · 两层与四个位置','Schedule · Two layers, four positions'),
    t('架构 · 编码与解码','Architecture · Encoder and decoder'),
    t('解码器 · I like tea','Decoder · I like tea'),
    t('实测分数 · 单行复算','Recorded scores · Local readout'),
    t('二维旋转 · 单对通道','Rotation · One pair of channels'),
    t('实测 · 第三个位置','Measured · Position three'),
    t('预测 · 错位一词','Prediction · One-token shift'),
    t('理论容量 · 单样本','Storage estimate · Batch of one')
  ];
  const hosts=nodes.map((node,i)=>{
    node.classList.add('n9');
    node.lang=en?'en':'zh-CN';
    node.innerHTML=`<div class="n9-meta"><span>${meta[i]}</span><button type="button" class="n9-reset" aria-label="${t('重置图','Reset figure')} 12.${i+1}">↺ ${t('重置','Reset')}</button></div><div class="n9-body"></div>`;
    return node.lastElementChild;
  });
  function reading(){
    const r=traces.records[state.who],p=probabilities(r.logits[2]);
    const win=p.indexOf(Math.max(...p));
    const vec=traces.records.map(z=>[z.embedding[2],...z.layers.map(o=>o.h[2])]);
    const avg=vec[0].map((v,i)=>v.reduce((s,x,j)=>s+Math.abs(x-vec[1][i][j]),0)/8);
    const labels=[t('查表后','Embedding'),t('第一块','Block 1'),t('第二块','Block 2')];
    const max=Math.max(...vec.flat(2).map(Math.abs));
    const heat=v=>`<span class="n9-heat" aria-hidden="true">${v.map((x,i)=>`<i style="background:${x<0?'var(--n9-purple)':'var(--n9-green)'}; opacity:${.13+.87*Math.abs(x)/max}" title="${i+1} · ${fmt(x,6)}"></i>`).join('')}</span>`;
    hosts[0].innerHTML=`<div class="n9-pad">
      ${controls(first(),options('coord',t('通道','Channel'),[1,2,3,4,5,6,7,8]))}
      <div class="n9-sentence" aria-live="polite"><b>${r.tokens[0]}</b><b>like</b><b>tea</b><span>→</span><strong>${traces.vocab[win]}</strong><em>${(p[win]*100).toFixed(3)}%</em></div>
      <div class="n9-track"><span>tea</span>${labels.map(s=>`<b>${s}</b>`).join('')}
      ${[0,1].map(z=>`<div class="n9-strip ${state.who===z?'selected':''}"><strong>${z?'We':'I'} … tea</strong>${vec[z].map(v=>`<span>${heat(v)}${fmt(v[state.coord],6)}</span>`).join('')}</div>`).join('')}
      <span>${t('平均绝对差','Mean |Δ|')}</span>${avg.map(x=>`<b>${fmt(x)}</b>`).join('')}</div>
      ${note(t('每条色带有八个通道，绿色为正，紫色为负。数值显示选中通道，末行对八个通道取平均。首词选择同时作用于图 12.5 和 12.7。','Each strip shows eight channels. Green is positive and violet negative. The numbers show one channel and the last row averages all eight. The first token also sets Figures 12.5 and 12.7.'))}</div>`;
  }
  function classic(){
    figures.mountClassic(hosts[2],en);
    hosts[2].insertAdjacentHTML('beforeend','<div class="n9-visibility"></div>');
    visibility();
  }
  function visibility(){
    const m=state.target+1;
    const grid=(label,rows,cols,causal)=>{
      const cells=Array.from({length:rows*cols},(_,i)=>!causal || i%cols<=Math.floor(i/cols));
      return `<div><b>${label} · ${rows}×${cols}</b><div style="--cols:${cols}">${cells.map(show=>`<span class="${show?'n9-on':'n9-off'}">${show?1:0}</span>`).join('')}</div></div>`;
    };
    hosts[2].querySelector('.n9-visibility').innerHTML=controls(options('target',t('目标输入数','Target inputs'),[1,2,3]))+
      `<div class="n9-masks" aria-live="polite">${grid('E',3,3,false)}${grid('D',m,m,true)}${grid('C',m,3,false)}</div>`+
      note(t('行是查询，列是键。源端 E 读取全部三个输入，目标端 D 只读前缀，跨序列的 C 每一行都可见三个源词。','Rows index queries, columns index keys. E sees all three source words, D sees the target prefix and every row of C sees all three source words.'));
  }
  function attention(){
    const r=traces.records[state.who],b=r.layers[state.layer],j=state.row,h=state.head,c=state.vcoord,raw=b.scores[h],values=b.v[h];
    const weights=raw.map((scores,i)=>probabilities(scores.map((x,k)=>k>i && state.masked?-Infinity:x)));
    const vec=values[0].map((_,col)=>values.reduce((s,v,k)=>s+v[col]*weights[j][k],0));
    const frac=x=>x===0?'0':x<.00005?'&lt;0.0001':x>.99995&&x<1?'&gt;0.9999':fmt(x);
    const visible=(i,k)=>k<=i || !state.masked;
    const rows=weights.map((w,i)=>{
      const cells=w.map((x,k)=>`<span style="background:rgba(${k>i?'222,97,74':'30,166,135'},${!visible(i,k)?0:.08+.45*x})">${visible(i,k)?frac(x):'×'}</span>`).join('');
      return button('row',i,`<strong>${r.tokens[i]}</strong>${cells}`,i===j,'n9-weight');
    }).join('');
    hosts[4].innerHTML=`<div class="n9-pad">
      ${controls(first(),options('layer',t('块','Block'),[1,2]),options('head',t('头','Head'),[1,2]),options('masked',t('掩码','Mask'),[t('无遮挡','Off'),t('因果','Causal')]))}
      <div class="n9-att">
       <div class="n9-matrix" role="group" aria-label="${t('选择查询行','Select a query row')}">
         <div><span>Q ↓ K →</span>${r.tokens.map(k=>`<b>${k}</b>`).join('')}</div>${rows}
       </div>
       <div class="n9-terms">
        <div><b>${t('键','Key')}</b><b>${t('缩放分数','Score')}</b><b>V${'₁₂₃₄'[c]}</b><b>${t('加权项','Term')}</b></div>
        ${raw[j].map((v,k)=>`<div><span>${r.tokens[k]}</span><span>${fmt(v)}</span><span>${fmt(values[k][c])}</span><span>${visible(j,k)?fmt(values[k][c]*weights[j][k]):'0'}</span></div>`).join('')}
       </div>
      </div>
      ${controls(options('vcoord',t('值分量','Value component'),[1,2,3,4]))}
      <div class="n9-result" aria-live="polite">${r.tokens[j]} → [${vec.map((v,i)=>i===c?`<b>${fmt(v)}</b>`:fmt(v)).join(', ')}]</div>
      ${note(t('点击矩阵的一行。分数是遮挡前的点积除以 2。把这一行的三个权重分别乘以对应的值，求和得到高亮的分量。','Select a row. Scores are dot products divided by two before masking. Multiply each weight by the corresponding value and sum the three terms to get the highlighted component.'))}
      ${state.masked?'':`<div class="n9-alert">${j<2?t('红色表示允许读取未来位置。','Rose cells expose later positions.'):t('末行没有未来列。试选前两行。','The last row has no future keys. Try either earlier row.')} ${t('仅在存下的分数和值上局部复算，未重跑后续网络。','Only the stored scores and values are used. Later layers have not been rerun.')}</div>`}
    </div>`;
  }
  function residual(){
    const r=traces.records[state.who],l=state.resLayer,b=r.layers[l],j=state.ch;
    const X=(l?r.layers[0].h:r.embedding)[2],U=b.u[2],H=b.h[2];
    const rows=[X,U.map((v,k)=>v-X[k]),U,H.map((v,k)=>v-U[k]),H], peak=Math.max(...rows.flat().map(Math.abs));
    const names=['X','+ Attn','= U','+ FFN','= H'];
    const controls12=X.map((_,i)=>button('ch',i,i+1,i===j)).join('');
    const bars=rows.map((r,k)=>`<span>${names[k]}</span>${r.map((v,i)=>button('ch',i,
      `<i style="background:${v<0?'var(--n9-purple)':'var(--n9-green)'};${v<0?'right':'left'}:50%;width:${Math.abs(v)/peak*49}%"></i>`,
      i===j,'n9-channel',`title="${fmt(v,6)}" aria-label="${t('通道','Channel')} ${i+1}, ${names[k]}, ${fmt(v,6)}"`)).join('')}`).join('');
    hosts[6].innerHTML=`<div class="n9-pad">
     ${controls(first(),options('resLayer',t('块','Block'),[1,2]),'<span>tea · T = 3</span>')}
     <div class="n9-res"><span></span>${controls12}${bars}</div>
     <div class="n9-result" aria-live="polite">${t('通道','Channel')} ${j+1}
      ${[0,2].map(k=>`<div>${k?'H':'U'} ≈ ${fmt(rows[k][j])} ${rows[k+1][j]<0?'−':'+'} ${fmt(Math.abs(rows[k+1][j]))} ≈ <b>${fmt(rows[k+2][j])}</b></div>`).join('')}
     </div>
     ${note(t('细线标记零，负数向左，正数向右。点选任一通道，依次检查注意力与前馈分支的两次相加。','The center line marks zero. Negative values extend left and positive values right. Select any channel to inspect both residual additions.'))}
    </div>`;
  }
  function rotation(){
    const host=hosts[5],theta=Math.PI/3;
    const slider=(name,label,max,value,min=0,step=1)=>
      `<label><span>${label}</span><input data-var="${name}" type="range" min="${min}" max="${max}" step="${step}" value="${value}" aria-label="${label}"><output></output></label>`;
    host.innerHTML=`<div class="n9-pad">
      <div class="n9-bar">${[[2,3,0],[2,3,3],[2,4,3]].map((tuple,i)=>`<button type="button" data-example="${i}">${['(2, 3)',t('同移 → (5, 6)','Shift both → (5, 6)'),t('移键 → (5, 7)','Move K → (5, 7)')][i]}</button>`).join('')}</div>
      <div class="n9-rotate">
       <svg viewBox="0 0 300 277" role="img"></svg>
       <div class="n9-ranges">
        ${slider('m',t('查询位置 m','Query m'),9,2)}
        ${slider('n',t('键位置 n','Key n'),9,3)}
        ${slider('shift',t('共同平移','Shift both'),6,0)}
        <div class="n9-bar" role="group" aria-label="${t('每步弧度','Radians per step')}">
          ${['π/3','1','0.01',t('自定','Other')].map((s,i)=>`<button type="button" data-freq="${i}">${s}</button>`).join('')}
        </div>
        ${slider('theta',t('每步弧度 θ','Radians θ'),1.5,1,.01,.01)}
       </div>
      </div>
      <div class="n9-result" aria-live="polite"></div>
      ${note(t('两根向量都从 (1, 0) 出发。独立设例取每步 π/3，训练模型中的两对通道实际用 1 和 0.01 弧度。','Both vectors start at (1, 0). This example uses π/3 per step. The two channel pairs in the trained model use 1 and 0.01 radians.'))}
    </div>`;
    const inputs=Array.from(host.querySelectorAll('input')), svg=host.querySelector('svg');
    const presets=host.querySelectorAll('[data-example]'), freqs=host.querySelectorAll('[data-freq]');
    let idx=0;
    const [q,k,shift,angle]=inputs;
    function draw(){
      const w=[theta,1,.01,+angle.value][idx],m=+q.value+(+shift.value),n=+k.value+(+shift.value);
      const dot=Math.cos((n-m)*w),Q=m*w,K=n*w;
      inputs.forEach((el,i)=>el.nextElementSibling.textContent=i===3&&idx===0?'π/3':el.value);
      angle.disabled=idx!==3;angle.setAttribute('aria-valuetext',idx===0?'π/3':String(w));
      freqs.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===idx)));
      presets.forEach((b,i)=>b.setAttribute('aria-pressed',String(!idx&&m===[2,5,5][i]&&n===[3,6,7][i])));
      const r=98,pt=(a,s=r)=>[150+s*Math.cos(a),137-s*Math.sin(a)];
      const arc=Array.from({length:45},(_,i)=>pt(Q+(K-Q)*i/44,40).join(',')).join(' ');
      const vector=(a,hue,name,delta=0)=>{
        const [x,y]=pt(a), [tx,ty]=pt(a+delta,117);
        return `<g stroke="${hue}" stroke-width="3" fill="${hue}">
         <line x1="150" y1="137" x2="${x}" y2="${y}" />
         <path d="M-10 -4 L1 0 L-10 4Z" transform="translate(${x} ${y}) rotate(${-180*a/Math.PI})"/>
         <text x="${tx}" y="${ty+5}" fill="${hue}" stroke="none" text-anchor="middle" font-weight="700">${name}</text></g>`;
      };
      const together=dot>.966;
      svg.innerHTML=`<circle cx="150" cy="137" r="98" fill="#302e51" stroke="#9692bb"/>
       <path d="M22 137H278M150 10V264" fill="none" stroke="#59577b"/>
       ${Array.from({length:12},(_,i)=>`<circle cx="${pt(i*theta/2)[0]}" cy="${pt(i*theta/2)[1]}" r="2.5" fill="#9692bb"/>`).join('')}
       <polyline points="${arc}" fill="none" stroke="#ffcf83" stroke-width="2" stroke-dasharray="3 2"/>
       ${vector(Q,'#87e3c6','Q',together?.16:0)}${vector(K,'#c9adff','K',together?-.16:0)}
       <circle cx="150" cy="137" r="4" fill="#f3f1fd"/>`;
      if(together)svg.querySelector('g:nth-of-type(2) line').setAttribute('stroke-dasharray','5 5');
      const label=`Q(${m}) · K(${n}) = cos(${n-m} × ${idx===0?'π/3':w}) ≈ ${fmt(dot)}`;
      svg.setAttribute('aria-label',label);
      host.querySelector('.n9-result').textContent=label;
    }
    presets.forEach((b,i)=>b.onclick=()=>{q.value=2;k.value=i===2?4:3;shift.value=i?3:0;idx=0;angle.value=theta;draw()});
    freqs.forEach((b,i)=>b.onclick=()=>{idx=i;if(i<3)angle.value=[theta,1,.01][i];draw()});
    inputs.forEach(el=>el.oninput=draw);
    angle.value=theta;draw();
  }
  function budget(){
    const {demo,span,kv}=state;
    const lengths=[3,1024,2048,4096,8192,16384,32768];
    const length=lengths[span],heads=demo?32:2,depth=demo?32:2,d=demo?128:4,bytes=demo?2:4;
    const kvHeads=demo?[32,8,1][kv]:2;
    const score=heads*length**2*bytes,cache=2*depth*kvHeads*length*d*bytes;
    const units=n=>{
      for(const [divisor,unit] of [[2**30,'GiB'],[2**20,'MiB'],[1024,'KiB']])
        if(n>=divisor && n%divisor===0)return n/divisor+' '+unit;
      return n+' B';
    };
    hosts[8].innerHTML=`<div class="n9-pad">
      ${controls(options('demo',t('配置','Model'),[t('两层 · FP32','Two layers · FP32'),t('扩展算例 · FP16','What if · FP16')]),demo?options('kv',t('KV 头','KV heads'),[32,8,1]):'')}
      ${controls(options('span',t('长度','Length'),['3','1K','2K','4K','8K','16K','32K']))}
      <div class="n9-bytes" aria-live="polite">
        ${[score,cache].map((n,i)=>`<div>
          <span>${i?t(`全部 ${depth} 层的键和值`,`KV across ${depth} layers`):t('一层完整分数','One layer of scores')}</span>
          <strong>${units(n)}</strong>
          <div><i style="width:${n/Math.max(score,cache)*100}%"></i></div>
          <small>${i?`2 × ${depth} × ${kvHeads} × ${length} × ${d} × ${bytes}`:`${heads} × ${length}² × ${bytes}`} B</small>
        </div>`).join('')}
      </div>
      ${note(t(`每层 ${heads} 个查询头，每头宽 ${d}，每数 ${bytes} 字节。1K = 1024。按原始字节数线性比较，只作容量外推。优化实现可能省去整张分数表，实际峰值还取决于其他分配。`,`${heads} query heads per layer, width ${d}, ${bytes} bytes per number. 1K = 1024. Bars compare raw bytes on a linear scale. This is a sizing estimate. Optimized kernels may omit the full table and peak memory depends on other allocations.`))}
    </div>`;
  }
  const render=[reading,()=>figures.mountSchedule(hosts[1],en),classic,()=>figures.mountModern(hosts[3],en),attention,rotation,residual,()=>figures.mountGeneration(hosts[7],en),budget];
  const keys=[['who','coord'],[],['target'],[],['who','layer','head','masked','row','vcoord'],[],['who','resLayer','ch'],[],['span','kv','demo']];
  function sync(){reading();attention();residual()}
  nodes.forEach((node,i)=>{
    render[i]();
    const reset=node.querySelector('.n9-reset');
    reset.onclick=()=>{
      keys[i].forEach(k=>state[k]=defaults[k]);
      if(keys[i].includes('who'))sync();
      else render[i]();
    };
    hosts[i].onclick=e=>{
      const control=e.target.closest('button[data-set12]');
      if(!control)return;
      const {set12:k,index:v}=control.dataset;
      if(!keys[i].includes(k))return;
      const prev=control.getBoundingClientRect().top;
      state[k]=Number(v);
      if(k==='who')sync();
      else if(k==='target')visibility();
      else render[i]();
      const next=hosts[i].querySelector(`[data-set12="${k}"][data-index="${v}"]`);
      if(next){
        next.focus({preventScroll:true});
        const delta=next.getBoundingClientRect().top-prev;
        if(Math.abs(delta)>4)window.scrollBy({top:delta,behavior:'instant'});
      }
    };
  });
};

})();
