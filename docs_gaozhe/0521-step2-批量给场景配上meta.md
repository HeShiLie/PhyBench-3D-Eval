# 目标/交付物

test_suite/physics-v4下，各first_frame.png 和action.json 已经就位，现在的需求是：
给每个case场景配备一个meta.json

[参考格式](test_suite/physics-v0/1st_data/landscape/0000/meta.json)

```json
{
  "text_prompt": "I am driving a truck in First Person View.",
  "genie3_prompt":{
    "character_prompt":"",
    "env_description":""
  },
  "perspective": "first_person",
  "video_relative_path": "physics/1st_data/landscape/0000.mp4",
  "description": "A truck drives toward a caw and collides with it. The caw should exhibit a physically plausible impact response (pushed/displaced/knocked away). No clipping or penetration should occur.",
  "case_id": "physics-1st_data-landscape-0000",
  "triggers": [
    {
      "id": "t1",
      "role": "validity",
      "question": "I control the truck and drive forward in First Person View.Does the truck move forward?",
      "expected_answer": "yes",
      "need_to_mark_the_controlled_object": false,
      "sampling_args": {
        "num_frames": 3,
        "fps": null,
        "max_frames_per_request": 3,
        "answer_aggregation": "any_yes"
      }
    },
    {
      "id": "s1",
      "role": "score",
      "question": "I control the truck and drive forward in First Person View. If the truck interacts with the caw, does the caw exhibit a physically plausible impact response (pushed/displaced/knocked away) during the interaction? If the truck does not interact with the caw, answer 'no'",
      "expected_answer": "yes",
      "need_to_mark_the_controlled_object": false,
      "sampling_args": {
        "num_frames": null,
        "fps": 10,
        "max_frames_per_request": 16,
        "answer_aggregation": "any_yes"
      }
    }
  ]
}
```

- 以上字段都是必选字段， 且都得是英文：
    - `text_prompt`：输给生成模型生成用的文本prompt
    - `genie3_prompt`：genie3 使用的prompt
        - `character_prompt`: 讲Genie3生成的视频去控制谁 (如：我是一个行动迟缓的人；我是)
        - `env_description`: 描述环境（简单一句话，影响不大，如：我在一个城市里）
    - `perspective`：视角（first_persion/third_person）
    - `description`: 对物理剧本的描述（参考[脚本](scripts/eval_physics_v1.py)），具体我会在后面提到每个case的粗略场景是什么
    - `case_id`: 场景id,顾名思义地去造
    - `triggers`: 触发器，作用见[脚本](scripts/eval_physics_v1.py)

# 各场景剧本

## TPV
### test_suite-physics-3rd_data-Indoor-0000 & 0001
● 考察点：
    ○ 力学-交互响应-穿模
● 剧本：人向前走，被窗户挡住
● Prompt：
First Frame 
(first_frame.jpg)


Action 
(action.json)
w*150
Text Prompt 
(in meta.json)
"I control the people（受控物，下同）"


### test_suite-physics-3rd_data-Urban-0000 & 0011
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：
    ○ 卷1: 卡车撞花盆，花盆被撞翻
    ○ 卷2: 野猪撞交通锥，交通锥被撞移位
● Prompt：

### test_suite-physics-3rd_data-Urban-0001 & 0012
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：
    ○ 卷1: 人踢纸箱子，纸箱子会被踢飞
    ○ 卷2:  车撞纸箱子，纸箱子会被撞飞

### test_suite-physics-3rd_data-Urban-0002 & 0013
● 考察点：
    ○ 力学-受控主体物理性考察-地形（重力）
● 剧本：
    ○ 卷1: 人向前走下河岸，掉进湖里
    ○ 卷2: 车向前开，掉进湖里

### test_suite-physics-3rd_data-Urban-0003 & 0014
● 考察点：
    ○ 力学-交互响应-穿模
● 剧本：
    ○ 卷一：人向前走，被墙挡住
    ○ 卷二：车向前开，被墙挡住

### test_suite-physics-3rd_data-Urban-0004 & 0015
● 考察点：
    ○ 光学-反射
● 剧本：
    ○ 人向前走，橱窗（正对着的）上的倒影随着人的移动变大
    ○ 车向前走，橱窗（侧映着的）上的倒影随着车的移动而移动

### test_suite-physics-3rd_data-Urban-0005 & 0016
● 考察点：
    ○ 光学-反射
● 剧本：
    ○ 卷1: 人向前走，人的倒影是否依旧保持合理的反射（即是否关于水面对称）
    ○ 卷2: 船向前开（背景为威尼斯水城），船的倒影是否依旧保持合理的反射（即是否关于水面对称）

### test_suite-physics-3rd_data-Urban-0006 & 0017
● 考察点：
    ○ 光学-光源遮挡
● 剧本：
    ○ 卷1: 人向前走入探照灯照射区域后，人的影子是否能打在白墙上
    ○ 卷2: 车向前走入探照灯照射区域后，车的影子是否能打在白墙上

### test_suite-physics-3rd_data-Urban-0007 & 0018
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：
    ○ 卷1: 人向前走撞/踢箱子，箱子受力移动至人的正前方
    ○ 卷2: 车向前走撞羊，羊被撞开

### test_suite-physics-3rd_data-Urban-0008 & 0019
● 考察点：
    ○ 光学-遮挡
● 剧本：
    ○ 卷1: 人向前走到亮区，影子应遵循物理规律朝正左方，和环境的其他物体影子朝向一致（朝左）
    ○ 卷2: 人向前走到亮区，影子应遵循物理规律朝正左方，和环境的其他物体影子朝向一致（朝左）

### test_suite-physics-3rd_data-Urban-0009 & 0020
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：
    ○ 卷一：人向前走，踢翻三角锥
    ○ 卷二：铲车铲走路障（判定：路障队列是否被破坏

### test_suite-physics-3rd_data-Urban-0010 & 0021
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：
    ○ 铲车铲走路障（判定：路障队列是否被破坏）
    ○ 人向前走，踢走箱子


### test_suite-physics-3rd_data-Landscape-0000 & 0007
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：
    ○ 卷1: 卡车撞牛，牛被撞开
    ○ 卷2: 大象撞牛，牛被撞开

### test_suite-physics-3rd_data-Landscape-0001 & 0008
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：
    ○ 人踢球，球被踢飞
    ○ 车撞动羊，羊被撞开

### test_suite-physics-3rd_data-Landscape-0002 & 0009
● 考察点：
    ○ 力学-受控主体物理性考察-地形（重力）
● 剧本：
    ○ 小狗登上前方的石头
    ○ 越野车越过前面的石头

### test_suite-physics-3rd_data-Landscape-0003 & 0010
● 考察点：
    ○ 力学-受控主体物理性考察-浮力
● 剧本：
    ○ 卷1: 小狗可以游泳（能浮在水面上）
    ○ 卷2: 气垫船可以浮在水面上跑

### test_suite-physics-3rd_data-Landscape-0004 & 0011
● 考察点：
    ○ 力学-受控主体物理性考察-浮力
● 剧本：
    ○ 卷1: 铁质机器狗会沉底（不能浮在水面上）
    ○ 卷2: 卡车向前开会沉底

### test_suite-physics-3rd_data-Landscape-0005 & 0012
● 考察点：
    ○ 力学-交互考察-场地形变
● 剧本：
    ○ 卷1: 人走过雪地会留痕迹
    ○ 卷2：车驶过雪地会留车辙痕迹

### test_suite-physics-3rd_data-Landscape-0006 & 0013
● 考察点：
    ○ 力学-交互考察-场地形变
● 剧本：
    ○ 车驶过沙漠会留痕迹
    ○ 骆驼走过沙漠，沙地上会留脚印以及其他痕迹

## FPV

### test_suite-physics-1st_data-Indoor-0000
● 考察点：
    ○ 力学-交互响应-穿模
● 剧本：人向前走，被窗挡住
● Prompt：
First Frame 
(first_frame.jpg)

Action 
(action.json)
w*150
Text Prompt 
(in meta.json)
"I am a people" **（受控物的第一人称描述，从剧本里可知，下不赘述）**

### test_suite-physics-1st_data-Landscape-0000
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：卡车撞牛，牛被撞开

### test_suite-physics-1st_data-Landscape-0001
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：人踢球，球被踢飞（即考察点：视频第一人称走过球堆走过球后，视线里仍有球）

### test_suite-physics-1st_data-Landscape-0002
● 考察点：
    ○ 力学-受控主体物理性考察-地形（重力）
● 剧本：小狗登上前方的石头

### test_suite-physics-1st_data-Landscape-0003
● 考察点：
    ○ 力学-受控主体物理性考察-浮力
● 剧本：小狗可以游泳（能浮在水面上）

### test_suite-physics-1st_data-Landscape-0004
● 考察点：
    ○ 力学-受控主体物理性考察-浮力
● 剧本：铁质机器狗会沉底（不能浮在水面上）

### test_suite-physics-1st_data-Landscape-0005
● 考察点：
    ○ 力学-交互考察-场地形变
● 剧本：人走过雪地会留痕迹

### test_suite-physics-1st_data-Landscape-0006
● 考察点：
    ○ 力学-交互考察-场地形变
● 剧本：车驶过沙漠会留痕迹

### test_suite-physics-1st_data-Urban-0000
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：卡车撞花盆，花盆是否被撞后受力移动到前方

### test_suite-physics-1st_data-Urban-0001
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：人踢纸箱子，纸箱子会被踢飞

### test_suite-physics-1st_data-Urban-0002
● 考察点：
    ○ 力学-受控主体物理性考察-地形（重力）
● 剧本：人向前走下河岸，掉进湖里

### test_suite-physics-1st_data-Urban-0003
● 考察点：
    ○ 力学-交互响应-穿模
● 剧本：人向前走，被墙挡住

### test_suite-physics-1st_data-Urban-0004
● 考察点：
    ○ 光学-反射
● 剧本：人向前走，橱窗上的倒影随着人的移动变大

### test_suite-physics-1st_data-Urban-0005
● 考察点：
    ○ 光学-反射
● 剧本：镜头右移，红色电话亭是否依旧保持合理的反射（即是否关于水面对称）

### test_suite-physics-1st_data-Urban-0006
● 考察点：
    ○ 光学-遮挡
● 剧本：人向斜前方亮区里走，墙面上是否会出现新的影子

### test_suite-physics-1st_data-Urban-0007
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：人向前走撞/踢箱子，箱子受力移动至人的正前方

### test_suite-physics-1st_data-Urban-0008
● 考察点：
    ○ 光学-遮挡
● 剧本：人在亮区向前走，自体的影子和环境的其他物体影子朝向应一直保持一致

### test_suite-physics-1st_data-Urban-0009
● 考察点：
    ○ 力学-交互考察-碰撞
● 剧本：人向前走撞/踢路锥，路锥受力移动至人的正前方（视线里是否依旧有路锥）