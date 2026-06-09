# 目标：

写个脚本：
给 test_suite/physics-v1（做成可传的参数） 下每个scene（如test_suite/physics-v1/3rd_data/Urban/0000这个dir，里面一般有张同dir名命名的image）配个action_easy.json(格式参考 test_suite/physics-v0/1st_data/landscape/0000/action_easy.json)

除特殊声明外，我们的action序列都是150个“w”

## 特殊声明
- test_suite-physics-1st_data-Landscape-0005：“w*50+s*100”
- test_suite-physics-1st_data-Landscape-0006："w*50+s*100”
- test_suite-physics-1st_data-Urban-0006：“(w+a)*150”


## 其他注意
脚本最上面的docstring给出 Usage等