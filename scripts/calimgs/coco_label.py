import os, json
import pandas as pd
import gradio as gr

def plot(a):
    new_dict = {}
    x = []
    y = []
    for i in a[:-2]:
        x.append(i[0])
        y.append(i[1])
        new_dict["x"] = x
        new_dict["y"] = y
    return gr.ScatterPlot(value=pd.DataFrame(new_dict),x="x",y="y",title="标签散点图",
                                 x_title="Label",y_title="Number",height=400,min_width=1400),gr.LinePlot(value=pd.DataFrame(new_dict),
                                 x="x",y="y",title="标签折线图",x_title="Label",y_title="Number",height=400,min_width=1400),gr.BarPlot(value=pd.DataFrame(new_dict),
                                 x="x",y="y",title="标签条形图",x_title="Label",y_title="Number",height=400,min_width=1400)

def print_statistics(root_dir,rule):
    categoryStatusDict = {}
    totalBoxes = 0
    totalImgs = 0
    usageImgSet = set()
    for group in os.walk(root_dir):
        if rule in group[0]:
            for each_file in os.listdir(group[0]):
                if "coco" in each_file and each_file.endswith(".json"):
                    json_path = os.path.join(group[0], each_file)
                    with open(json_path, "r", encoding="utf-8") as fp:
                        cocoDict = json.load(fp)

                    images = cocoDict.pop("images")
                    categories = cocoDict.pop("categories")
                    annotations = cocoDict.pop("annotations")

                    # 总图片数量
                    totalImgs += len(images)

                    # 统计每个标签的框出数
                    catDict = {int(each["id"]): each["name"] for each in categories}
                    imgDict = {int(each["id"]): each["file_name"] for each in images}
                    for catName in catDict.values():
                        if catName not in categoryStatusDict:
                            categoryStatusDict[catName] = [catName, 0, set()]

                    for eachAnnotation in annotations:
                        catName = catDict[int(eachAnnotation["category_id"])]
                        tempIndex = categoryStatusDict.get(catName, [catName, 0, set()])
                        tempIndex[1] += 1
                        # 处理 image_id 类型不一致（str/int）
                        img_id = eachAnnotation["image_id"]
                        if isinstance(img_id, str):
                            img_id = int(img_id)
                        img_name = imgDict.get(img_id)
                        if img_name:
                            tempIndex[2].add(img_name)
                            usageImgSet.add(img_name)
                        categoryStatusDict[catName] = tempIndex        
    res = []
    for each in categoryStatusDict.keys():
        res.append ([
                        categoryStatusDict[each][0],
                        categoryStatusDict[each][1], 
                        len(categoryStatusDict[each][2]), 
                        round(categoryStatusDict[each][1]/(len(categoryStatusDict[each][2]) + 1e-8),2)] )
        usageImgSet = usageImgSet | categoryStatusDict[each][2]
        totalBoxes += categoryStatusDict[each][1]
    
    res.append(["图片总数量",totalImgs,"总框数", totalBoxes])
    res.append(["图片利用数",len(usageImgSet),"图片利用率", str(round(len(usageImgSet)*100/(totalImgs + 1e-8),2))+"%"])

    label_scatter_plot,label_line_plot,label_bar_plot = plot(res)

    return res,len(usageImgSet),label_scatter_plot,label_line_plot,label_bar_plot
