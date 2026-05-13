# Import library
import cv2
import numpy as np
from sklearn.cluster import KMeans
import json
import datetime
import pandas as pd
from ultralytics import YOLO


# Goal post
class blk_border():
    """
    Remove black border with Opencv method.
    Simple usage create class object:
        zoom_obj = blk_border()
    jpg_out,tif_res_p =zoom_obj.pair_process(jpg_img,tif_img)                 
    tif_res_f = zoom_obj.tif_process(tif_res_p)
    tif_res = zoom_obj.tif_process(tif_res_f)
    
    if zoom_obj.check_dimension(jpg_out,tif_res):
        # pass show image jpg_out and tif_res
    else:
        if zoom_obj.check_dimension(jpg_out,tif_res_f):
            tif_res = tif_res_f
        else:
            tif_res = tif_res_p
        # pass show image jpg_out and tif_res

    """
    def __init__(self) :
        self.blur_size = 5
        # Jpg H value allowed percentage. Smaller value indicate allowed range larger. Value 0 - 1.0
        self.jpg_height_percent = 0.5
        self.jpg_width_percent = 0.5
        # Percentage allow the start of x coordinate. Value 0 - 1.0
        self.tif_width_percent = 0.5
        self.morp_kernel = 5
        self.thres_check_w = 85
        self.thres_check_h = 85
        self.magic_num = 2
        self.padding_size = 1

    def pair_process(self,jpg_img,tif_img):
        """
        Extracts a single object from JPG image, prioritizing rectangular contours. Translate JPG coordinate to TIF coordinate according to ratio.
        Ratio calculated by dividing TIF image shape with JPG image shape.

        Args:
            jpg_img (numpy.ndarray): The input image as a NumPy array in 3 channels.
            tif_img (numpy.ndarray): The input image as a NumPy array in 3 channels.
        Returns:
            numpy.ndarray: Clean image as a NumPy array.
        """
        j_height,j_width = jpg_img.shape[0],jpg_img.shape[1] 
        new_height,new_width = tif_img.shape[0],tif_img.shape[1]

        width_ratio = new_width/j_width
        height_ratio = new_height/j_height
        
        # check whether image is three channel or nots
        if jpg_img.ndim == 3:
            temp_img = cv2.cvtColor(jpg_img,cv2.COLOR_BGR2GRAY)
        else:
            temp_img = jpg_img

        temp_img = cv2.blur(temp_img,(self.blur_size,self.blur_size))
            
        _,th3 = cv2.threshold(temp_img,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(th3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        largest_area_contour = max(contours,key=cv2.contourArea)
        
        x, y, w, h = cv2.boundingRect(largest_area_contour)
        
        epsilon = 0.025 * cv2.arcLength(largest_area_contour, False)  # Approximation accuracy
        approx = cv2.approxPolyDP(largest_area_contour, epsilon, True)
        
        x_arr=np.unique(approx[:, 0, 0]) 
        temp_arr =  np.sort(approx[:, 0, 0])
        
        if temp_arr is not None:
            if len(approx)>4:
                filt_arr = temp_arr[temp_arr<int(temp_img.shape[1]*self.jpg_width_percent)]
                if len(filt_arr) >1:
                    start_x = filt_arr[1]
                    x2 = x_arr[-2]                    
                else:
                    start_x = x 
                    x2 = temp_img.shape[1]
            elif len(approx) == 4:
                start_x = temp_arr[1] 
                x2 = temp_arr[-2]
            else:        
                start_x = x_arr[0]
                x2=x_arr[-1]  
        else:
            start_x = x
            x2 = temp_img.shape[1]  
            
        if h < int(jpg_img.shape[0]*self.jpg_height_percent):
            y = 0
            h = jpg_img.shape[0]
        
        # Get tif coordinate    
        new_y = round(y* height_ratio)
        new_h = round(h* height_ratio)
        
        new_x = round(start_x*width_ratio)
        new_x2 = round(x2*width_ratio)
        
        new_x=np.clip(new_x-self.magic_num,0,temp_img.shape[1])
        
        res_img_tif = tif_img[new_y:new_y+new_h,new_x:new_x2]
        res_img_jpg = jpg_img[y:y+h,start_x:x2]

        #Add padding with size 10 (top, bottom, left, right) and black color        
        res_img_jpg = cv2.copyMakeBorder(res_img_jpg,self.padding_size,0,self.padding_size,self.padding_size,cv2.BORDER_CONSTANT, value=[0, 0, 0]) 
              
        
        return res_img_jpg,res_img_tif


    def tif_process(self,tif_img):
        """
        Extracts a single object from an image, prioritizing rectangular contours.

        Args:
            jpg_img (numpy.ndarray): The input image as a NumPy array.

        Returns:
            numpy.ndarray: The extracted object as a NumPy array.
        """

        # check whether image is three channel or nots
        if tif_img.ndim == 3:
            temp_img = cv2.cvtColor(tif_img,cv2.COLOR_BGR2GRAY)
        else:
            temp_img = tif_img

        # Convert to grayscale and blur for noise reduction    
        temp_img = cv2.blur(temp_img,(self.blur_size,self.blur_size)) 
        
        # Apply Otsu's thresholding for binary segmentation    
        _,th3 = cv2.threshold(temp_img,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        # Apply Opening
        kernel = np.ones((self.morp_kernel,self.morp_kernel),np.uint8)
        th3 = cv2.morphologyEx(th3, cv2.MORPH_OPEN, kernel)

        # Find contours with external retrieval mode and simple approximation
        contours, _ = cv2.findContours(th3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Select the contour with the largest area
        largest_area_contour = max(contours,key=cv2.contourArea)
        
        # Get bounding rectangle coordinates
        x, y, w, h = cv2.boundingRect(largest_area_contour)
        
        # Approximate contour with a polygon, aiming for a rectangle
        epsilon = 0.025 * cv2.arcLength(largest_area_contour, False)  # Approximation accuracy
        approx = cv2.approxPolyDP(largest_area_contour, epsilon, True)  
        
        temp_arr = np.sort(approx[:,0,0])
        if temp_arr is not None:
            if len(approx)>4:            
                filt_arr = temp_arr[temp_arr<int(temp_img.shape[1]*self.tif_width_percent)]
                            
                if len(filt_arr)>1:
                    start_x = filt_arr[1]
                    x2 = temp_arr[-2]
                else:
                    start_x = x 
                    x2 = temp_img.shape[1] 
            elif len(approx) == 4:            
                start_x = temp_arr[1] 
                x2 = temp_arr[-2]     
            else:            
                if temp_arr[1] >int(temp_img.shape[1]*self.tif_width_percent):
                    start_x = 0
                    x2 = temp_img.shape[1]
                else:       
                    start_x = temp_arr[1]
                    x2 = temp_img.shape[1]
        else:
            start_x = 0
            x2 = temp_img.shape[1]
        
        if h < temp_img.shape[0]/2:
            y = 0
        h = temp_img.shape[0]-y
        
        start_x = np.clip(start_x -2,0,temp_img.shape[1]) 
        res_img = tif_img[y:y+h,start_x:x2] 

        # Add padding
        res_img = cv2.copyMakeBorder(res_img,self.padding_size,0,self.padding_size,self.padding_size,cv2.BORDER_CONSTANT, value=[0, 0, 0]) 

        return res_img

   
    def jpg_process(self,jpg_img):
        """
        Extracts a single object from an image, prioritizing rectangular contours.

        Args:
            jpg_img (numpy.ndarray): The input image as a NumPy array.

        Returns:
            numpy.ndarray: The extracted object as a NumPy array.
        """

        # Convert to grayscale and blur for noise reduction    
        temp_img = cv2.cvtColor(jpg_img,cv2.COLOR_BGR2GRAY)
        temp_img = cv2.blur(temp_img,(self.blur_size,self.blur_size))
        
        # Apply Otsu's thresholding for binary segmentation    
        _,th3 = cv2.threshold(temp_img,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)

        # Find contours with external retrieval mode and simple approximation
        contours, _ = cv2.findContours(th3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Select the contour with the largest area
        largest_area_contour = max(contours,key=cv2.contourArea)
        
        # Get bounding rectangle coordinates
        x, y, w, h = cv2.boundingRect(largest_area_contour)
        
        # Approximate contour with a polygon, aiming for a rectangle
        epsilon = 0.025 * cv2.arcLength(largest_area_contour, False)  # Approximation accuracy
        approx = cv2.approxPolyDP(largest_area_contour, epsilon, True)
        
        x_arr=np.unique(approx[:, 0, 0]) 
        temp_arr =  np.sort(approx[:, 0, 0])
        
        if temp_arr is not None:
            if len(approx)>4:
                filt_arr = temp_arr[temp_arr<int(temp_img.shape[1]*self.jpg_width_percent)]
                if filt_arr is not None:
                    start_x = filt_arr[1]
                    x2 = x_arr[-2]                    
                else:
                    start_x = x 
                    x2 = temp_img.shape[1]
            elif len(approx) == 4:
                start_x = temp_arr[1] 
                x2 = temp_arr[-2]
            else:        
                start_x = x_arr[0]
                x2=x_arr[-1]  
        else:
            start_x = x
            x2 = temp_img.shape[1]
            
        if h < jpg_img.shape[0]/2:
            y = 0
            h = jpg_img.shape[0]
        
        res_img_jpg = jpg_img[y:y+h,start_x:x2]
        
        return res_img_jpg
      
    def check_dimension(self,jpg_img,tif_img):      
     
      j_height,j_width,_ = jpg_img.shape
      t_height,t_width,_ = tif_img.shape      
      
      
      check_val_w = int(t_width/int(j_width*self.width_ratio)*100)
      check_val_h = int(t_width/int(j_width*self.width_ratio)*100)
      if check_val_w <self.thres_check_w or check_val_h<self.thres_check_h:          
          return False
      else:
          return True
      
      
# Stamp detection
class stampDetection:
    
    def __init__(self,yolo_model):
        self.model = yolo_model
        self.classes = { 0: "HASE", 1: "HSBC"}
        
    def predict(self,image_or_path):
        if isinstance(image_or_path, np.ndarray):
            image = image_or_path
            if len(image.shape)==2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if isinstance(image_or_path, str) and image_or_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            gray_image = image = cv2.imread(image_or_path, cv2.IMREAD_UNCHANGED)
            image = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2RGB)

        result = self.model(image,verbose=False)

        class_list = result[0].boxes.cls.tolist()
        if len(class_list)==0:
            isStampExist = False
        else:
            isStampExist = True
            
            for idx in range(len(class_list)):
                xyxy = result[0].boxes.xyxy.tolist()[idx]
                xyxy = [int(i) for i in xyxy]
                cv2.rectangle(image, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (138,0,0), 1)
                cv2.putText(image, self.classes[class_list[idx]], (xyxy[0], xyxy[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (138,0,0), 1)

        return image,isStampExist
    
# Line detection
class lineDetection:
    def __init__(self,m):
        self.img_ori = None
        self.img = None
        self.img_draw = None
        self.toDraw = True        
        self.notify = False        
        self.startEnd = None
        #self.csvPath = r"C:\Users\Admin\Afif\code\linedenoising\KL705-lineProfile.csv"
        self.loc = []
        self.upperCut, self.lowerCut = 0,0
        self.h = None
        self.thresh_canny, self.crop_height = 0.9,20

        # Tuning Parameter
        self.th_border_binarize, self.th_border= 60,3
        self.th_canny = 0.9
        self.th_getDarkest = 30
        self.dT_ex=2
        # m1 or m4 --------------------------------------------------------------------
        self.m = m # default: m4 'm1' or 'm4'
        if self.m == 'm4':
            self.kmean_radiusROI = 10
            
            self.qn = 50 
            self.bt = 0.9999 
            self.bt2 = 0.90
            self.bt3 = 0.90 
            self.kmeanbin = 0.90
            
        elif self.m =='m1':
            self.qn, self.bt = 50,0.99
        
    def draw_detection(self,image,pred_y):
        radius = 4
        RGB = (138,0,0)
        thickness = 1

        img_draw = image.copy()
        if len(img_draw.shape) == 2:
            img_draw = cv2.cvtColor(img_draw, cv2.COLOR_GRAY2RGB)
        h,w,_ = img_draw.shape
        for y in pred_y:
            up = y - radius
            dn = y + radius
            if up<0: up=0
            if dn>w: dn = w
            img_draw = cv2.rectangle(img_draw,(0,up),(w,dn),RGB,thickness)

        return img_draw
    
    def rowboxfilter(self,imSrc, w):
        hei, wid = imSrc.shape
        imDst = np.zeros((hei, wid), dtype=np.float32)

        imCum = np.cumsum(imSrc, axis=1)

        imDst[:, :w+1] = imCum[:, w:2*w+1]
        imDst[:, w+1:wid-w] = imCum[:, 2*w+1:wid] - imCum[:, :wid-2*w-1]
        imDst[:, wid-w:] = np.repeat(imCum[:, -1:], w, axis=1) - imCum[:, wid-2*w-1:wid-w-1]

        return imDst
    
    def guided_filter_1d(self,I, p, radius, epsilon):
        height, width = I.shape
        N = self.rowboxfilter(np.ones([height, width]), radius)
        mean_I = self.rowboxfilter(I, radius) / N
        mean_p = self.rowboxfilter(p, radius) / N
        mean_Ip = self.rowboxfilter(I * p, radius) / N
        cov_Ip = mean_Ip - mean_I * mean_p

        mean_II = self.rowboxfilter(I*I, radius) / N
        var_I = mean_II - mean_I * mean_I
        a = cov_Ip / (var_I + epsilon)
        b = mean_p - a * mean_I
        mean_a = self.rowboxfilter(a, radius) / N
        mean_b = self.rowboxfilter(b, radius) / N

        q = mean_a * I + mean_b
        return q
    
    def guided_filter_2d(self,I, p, r, eps):
        smooth_image = self.guided_filter_1d(I.T, p.T, r, eps).T
        return smooth_image
    
    def predict(self,image,isPath=False):
        if isPath:
            self.img_ori = cv2.imread(image, cv2.IMREAD_UNCHANGED)
            self.img_draw = self.img_ori.copy()
            if len(self.img_ori.shape)==3:
                self.img = cv2.cvtColor(self.img_ori, cv2.COLOR_RGB2GRAY)
            else: self.img = self.img_ori
        else: 
            self.img_ori =  image
            self.img_draw = image.copy()
            # self.img = image.copy()
            if len(self.img_ori.shape)==3:
                self.img = cv2.cvtColor(self.img_ori, cv2.COLOR_RGB2GRAY)
            else: self.img = self.img_ori
        self.loc = []
        self.update_cut()

        return self.detectionFlow() 


    def detectionFlow(self):
        
        # 1. Line Detection + filter  
        self.loc,self.startEnd = self.flow_detectionCCV_LocalTH_Filter_tuningOffset()
        h, w = self.img.shape
        if not self.loc: 
            thicknesses,startEnd,startEnd_origin,loc_origin = self.fine_thickness(self.loc,self.startEnd,h)
            
        else:
            if self.toDraw: 
                self.img_draw = self.draw_detection(self.img_draw,self.loc)
                
            thicknesses,startEnd,startEnd_origin,loc_origin = self.fine_thickness(self.loc,self.startEnd,h)
            
            # 2. notification ------------------------------------------------------------------
            # if self.notify :
            #     description = {
            #         'loc_origin': loc_origin,
            #         'thicknesses': thicknesses,
            #         'startEnd_origin':startEnd_origin
            #     }
            # ID = 12
            # current_time = datetime.datetime.now()
            # with open(self.csvPath, mode='a', newline='') as file:
            #     writer = csv.writer(file)
            #     writer.writerow([ID,self.filename,current_time,2,description])

        return self.img_draw,self.loc,thicknesses,startEnd,startEnd_origin,loc_origin


    def update_cut(self):
            # Threshold the image to isolate the borders
            _, thresh = cv2.threshold(self.img, self.th_border_binarize, 255, cv2.THRESH_BINARY)

            # Find contours in the thresholded image
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Get the bounding rectangle for the largest contour
            c = max(contours, key = cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)

            # Adjust the bounding rectangle to enlarge the cropping area by 3 pixels
            x = x + self.th_border
            y = y + self.th_border
            w = w - self.th_border
            h = h - self.th_border
            
            self.upperCut, self.lowerCut = y+self.dT_ex,h-self.dT_ex

    def flow_detectionCCV_LocalTH_Filter_tuningOffset(self):    
        loc,self.left,error = self.lineDetection_Canny()
        
        loc4,lineList2,lineList3, mask = self.lineDetection_CV_returnLineList(self.img)

        if len(loc4)==0:return [],[]

        if self.m=='m1':
            loc4 = self.m1_filtering(lineList2, self.img)
        elif self.m=='m4':
            loc4 = self.LocalTH_Filter_TwoRange_Qn50_Kmean(lineList2, self.img)

        loc = list(set(loc4))
        new_loc = []
        for y in loc:
            new_y = self.dyTuningOffset(self.img_ori, y)
            if new_y==-1: pass
            else: new_loc.append(new_y)
            
        loc = list(set(new_loc))

        if not loc: return [],lineList3
        else: return loc,lineList3


    def lineDetection_Canny(self):
        size = self.img.shape

        # Apply GaussianBlur to reduce noise and help with edge detection
        blurred = cv2.GaussianBlur(self.img, (5, 5), 0)

        # Use Canny edge detector to find edges
        edges = cv2.Canny(blurred, 50, 150)

        # Use Hough Line Transform to detect lines
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=self.thresh_canny*size[1], maxLineGap=10)

        if lines is None: 
            error = -1
            left = 0
            loc = []
        else:
            # Draw the lines on the original image
            locu = []
            locd = []
            list_left= []

            for line in lines:
                up = np.mean(self.img[line[0][1]-1:line[0][1],:])
                down = np.mean(self.img[line[0][1]:line[0][1]+1,:])

                list_left.append(line[0])
                if down>up: locd.append(line[0][1])
                else: locu.append(line[0][1])

            if np.any(line[0]<30):
                left = np.min(list_left)
            else: 
                left=0
                
            all_diff = []
            loc = []
            if not locd or not locu: 
                error = -1
            else:
                for u in locu:
                    for d in locd:
                        if d-u >0 :all_diff.append(d-u)
                        else: all_diff.append(100)
                    min_diff = np.min(all_diff)
                    min_index = np.argmin(all_diff)
                    if (min_diff<15):
                        correct_d = locd[min_index]
                        loc.append(u+round((correct_d-u)/2))
                    all_diff = []

            if not loc: 
                error = -1
            else: 
                error = 0

        return loc,left,error


    def normalize(self,data):
        if np.max(data) == np.min(data):
            normalizedData = (data-np.min(data))
        else:
            normalizedData = (data-np.min(data))/(np.max(data)-np.min(data))
               
        return normalizedData,  np.min(data) , np.max(data)

    # Find darkest row

    def dyTuningOffset(self,img, y):
            LineAxis = round(y)
            start = int(LineAxis-5)
            end = int(LineAxis+5)
            
            #print(start,end," ---> ",self.upperCut,self.lowerCut)
            isnot5 = False
            if start<self.upperCut: 
                start=self.upperCut
                isnot5 = True
            if end> self.lowerCut: 
                end=self.lowerCut
            
            if end-start<=2: return -1
            
            img3 = img[start:end,self.left:self.left+self.th_getDarkest] 
            
            mean_row = np.mean(img3,axis=1) #by row  
            min_index = np.argmin(mean_row)
            

            if isnot5==False: return LineAxis-5+min_index
            else: return self.upperCut+min_index


    # cw method filtering using local threshold: determine full line or not full line -----------------------------------------------------
    def lineDetection_CV_returnLineList(self,image, radius=150,radius2=20,epsilon=0.6,epsilon2=0.4):
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            row, column = image.shape
            
            if column<=radius*2:
                radius = int(column/2)-1

            # Normalize the image
            image = image.astype(np.float32) / 255.0

            # Apply row-guided filtering
            # get the smooth image
            smooth_rows = self.guided_filter_1d(image, image, radius, epsilon)

            status = [np.min(smooth_rows), np.max(smooth_rows)]




            # get the high frequency part image
            highpart = image - smooth_rows
            status = [np.min(highpart), np.max(highpart)]


            n_highpart,_,_  = self.normalize(highpart)


            # Apply column-guided filtering
            # get the noise image
            noiseStripe = self.guided_filter_2d(smooth_rows, highpart, radius2, epsilon2)

            status = [np.min(noiseStripe), np.max(noiseStripe)]


            n_oriNoiseStripe,_,_  = self.normalize(noiseStripe)



            # method 2: turn noise positive value to zero -  no adding dark  and reduce the whitening by ratio of max
            magicThreshold =0.1
            oriMax  = np.max(noiseStripe)
            noiseStripe = noiseStripe  + (oriMax*magicThreshold)
            noiseStripe =  np.where(noiseStripe> 0, 0, noiseStripe)
            status = [np.min(noiseStripe), np.max(noiseStripe)]


            n_Met2NoiseStripe,_,_  = self.normalize(noiseStripe)



            # method 2.1 : filter out the non-line whitening
            thresh =0.9
            r, c = noiseStripe.shape

            calcu_noise_mask = np.where(noiseStripe< 0, 1, 0)

            for i in range(c):
                if sum(calcu_noise_mask[:,i]) < (r* thresh):
                    noiseStripe[:,i] = 0
                    calcu_noise_mask[:,i] = 0

            # texture image can be obtain from remove the noise from high frequency part image
            texture = highpart-noiseStripe

            # get the clean image
            im_output = image-noiseStripe

            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
            im_output = cv2.rotate(im_output, cv2.ROTATE_90_COUNTERCLOCKWISE)

            # Convert the denoised image back to the range [0, 255]
            im_output = (im_output * 255).astype(np.uint8)

            lineList=[]
            lineMask = cv2.rotate(calcu_noise_mask, cv2.ROTATE_90_COUNTERCLOCKWISE)
            noiseStripe = cv2.rotate(noiseStripe, cv2.ROTATE_90_COUNTERCLOCKWISE)

            r, c = lineMask.shape
            startLineRow =None
            endLineRow = None

            for i in range(r):
                if lineMask[i,0] == 1:
                    if startLineRow is None:
                        startLineRow = i

                if lineMask[i,0] == 0:
                    if startLineRow != None:
                        endLineRow = i-1
                        lineList.append(int((endLineRow+startLineRow)/2))
                        startLineRow = None
                        endLineRow = None

            if startLineRow != None :
                endLineRow = r-1
                lineList.append(int((endLineRow+startLineRow)/2))
                startLineRow = None
                endLineRow = None

            lineList2 = []
            lineList3 = []
            for i in range(r):
                if lineMask[i,0] == 1:
                    if startLineRow is None:
                        startLineRow = i

                if lineMask[i,0] == 0:
                    if startLineRow != None:
                        endLineRow = i-1
                        lineList2.append(startLineRow)
                        lineList2.append(endLineRow)
                        lineList3.append([startLineRow,endLineRow])
                        startLineRow = None
                        endLineRow = None

            if startLineRow != None :
                endLineRow = r-1
                lineList2.append(startLineRow)
                lineList2.append(endLineRow)
                lineList3.append([startLineRow,endLineRow])
                startLineRow = None
                endLineRow = None

            return lineList,lineList2,lineList3,noiseStripe

    def LocalTH_Filter_TwoRange_Qn50_Kmean(self,line_list, loadedImage):
            r,c = loadedImage.shape
            varianceList = []
            list_centre = [] # keep location
            
            startEnd = []
            isnotfull = []
            for i in range(0,len(line_list),2):
                start_line = line_list[i]
                end_line = line_list[i+1]+1 
                centre = int((line_list[i]+line_list[i+1])/2)
                thickness = end_line-start_line+1
                
                #pixel offset to excluded from detection
                offset = 8 

                if end_line < offset:
                    #print(f"{centre}: skipped. The height image is {r}. The startline({start_line}) should not be >{r - offset} ")
                    continue

                if start_line > r - offset:
                    #print(f"{centre}: skipped. The height image is {r}. The startline({start_line}) should not be >{r - offset} ")
                    continue
                
                row = loadedImage[start_line:end_line, :]

                adjust_start=start_line-2
                adjust_end=end_line+2

                cropStart = 0 if adjust_start <=0 else adjust_start
                cropEnd =  r if adjust_end >= r else adjust_end
                display = loadedImage[cropStart:cropEnd, :]

                set_Q_N = np.percentile(display, self.qn)
                
                thresUsed, binary_image =  cv2.threshold(display,set_Q_N,255,cv2.THRESH_BINARY)
                binary_image = np.where(binary_image==255,0,1)
                
                retach_back_binary = loadedImage.copy()
                retach_back_binary[:]=0
                retach_back_binary[cropStart:cropEnd, :] = binary_image
                norm_retach_back_binary,_,_ = self.normalize(retach_back_binary)
                
                binarized_rows = norm_retach_back_binary[start_line-2:end_line+2, :]
                b_r, b_c = binarized_rows.shape
                
                binary_thresh = self.bt
                binary_thresh2 = self.bt2
                
                centre = int((line_list[i]+line_list[i+1])/2)
                
                for j in range(b_r):
                    val = np.sum(binarized_rows[j,:])
                    
                    if val > b_c*binary_thresh:
                        list_centre.append(centre)
                        break
                    elif val> b_c*binary_thresh2:
                        #filter 2nd round
                        startEnd.append(line_list[i])
                        startEnd.append(line_list[i+1])
                        isnotfull.append(True)
                        isnotfull.append(True)
                        break
                        
           
            if len(startEnd)>0:
                list_centre2 = self.TwoRange_Kmean(startEnd, loadedImage,isnotfull)
                list_centre = np.concatenate((list_centre,list_centre2))

            return list_centre

    def TwoRange_Kmean(self,line_list, loadedImage,isnotfull):
        
            #preprocess
            #k1,k2,sd = 3,3,0.6
            #loadedImage[:,:10] = cv2.GaussianBlur(self.img[:,:10], (k1, k2), sd)
            #loadedImage[:,-10:] = cv2.GaussianBlur(self.img[:,-10:], (k1, k2), sd)
            
            r,c = loadedImage.shape
            #get inference
            #fileName = line_list[0] # file
            varianceList = []
            #print(fileName) [ [start=20,end=21],[start=120,end=122]] centre= [ 20,121] , i=2, index=1, i=4, index=2
            #[20,21,120,122,..........]

            list_centre = [] # keep location

            for i in range(0,len(line_list),2):
                start_line = line_list[i]
                end_line = line_list[i+1]+1 
                centre = int((line_list[i]+line_list[i+1])/2)
                

                #pixel offset to excluded from detection
                offset = 8 

                if end_line < offset:
                    continue

                if start_line > r - offset:
                    continue

                row = loadedImage[start_line:end_line, :]
              
                adjust_start=start_line-self.kmean_radiusROI
                adjust_end=end_line+self.kmean_radiusROI

                cropStart = 0 if adjust_start <=0 else adjust_start
                cropEnd =  r if adjust_end >= r else adjust_end
                display = loadedImage[cropStart:cropEnd, :]

                pixels = display.flatten()
                pixels2 = pixels.reshape(-1,1)

                # Define the number of clusters
                n_clusters = 3

                # Create and fit the model
                kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
                kmeans.fit(pixels2)

                # Get the cluster assignments for each pixel
                labels = kmeans.labels_

                # Get the cluster centers
                centers = kmeans.cluster_centers_
                clist = [centers[0][0],centers[1][0],centers[2][0]]
                clist = sorted(clist, reverse=True)
               
                th = clist[1]  + ((clist[0] - clist[1])/2)
                
                thresUsed, binary_image =  cv2.threshold(display,th,255,cv2.THRESH_BINARY)
                binary_image = np.where(binary_image==255,0,1)
                
                normBinary,_,_ = self.normalize(binary_image)


                retach_back_binary = loadedImage.copy()
                retach_back_binary[:]=0
                retach_back_binary[cropStart:cropEnd, :] = binary_image
                norm_retach_back_binary,_,_ = self.normalize(retach_back_binary)

                binarized_rows = norm_retach_back_binary[start_line-2:end_line+2, :]
                inverted_image = cv2.bitwise_not(binarized_rows)
                b_r, b_c = binarized_rows.shape

                #binary_thresh =0.95  #----------- 98  
                binary_thresh = self.kmeanbin
                binary_result =False
                

                for j in range(b_r):
                    val = np.sum(binarized_rows[j,:])
                    
                    arr = binarized_rows[j,:30]
                    arr2 = binarized_rows[j,-30:]
                    combined_arr = np.hstack((arr, arr2))
                    
                    diffs = np.diff(combined_arr)
                    indexes = np.where(diffs != 0)[0] + 1
                    groups = np.split(combined_arr, indexes)
                    groups = [arr for arr in groups if arr.size > 0]
                    if len(groups)==0: 
                        
                        max_consecutive_zeros=0
                    else:
                        
                        # Filter out zero groups
                        zero_groups = [group for group in groups if group[0] == 0]

                        # Calculate the length of each zero group
                        group_lengths = [len(group) for group in zero_groups]
                        

                        # Find the maximum length (number of consecutive zeros)
                        if len(group_lengths)==0: 
                            
                            max_consecutive_zeros=0
                        else: 
                            max_consecutive_zeros = max(group_lengths)
                    
                    if isnotfull[i]:
                        if np.sum(binarized_rows[j,:]) > b_c*binary_thresh and max_consecutive_zeros<7:
                            list_centre.append(centre)
                            
                            break
                    else:
                        print(centre,"inside Kmean:",round((val/b_c)*100,2))
                        print(f"{centre}, line gap at border:","did not checked")
                        if np.sum(binarized_rows[j,:]) > b_c*binary_thresh:
                            list_centre.append(centre)
                            break
                    

            
                    

            return list_centre

    # --------------------------------------------------------------------------------------------------------------

    def fine_thickness(self,pred_y,startEndALL,h):
        thicknesses = []
        startEnd = []
        startEnd_origin = []
        loc_origin = []
        for value in pred_y:
            loc_origin.append(h-value-1)
            for start, end in startEndALL:
                if start <= value <= end:
                    startEnd.append([start,end])
                    startEnd_origin.append([h-end-1,h-start-1])
                    thicknesses.append(end - start + 1)  # Add 1 to include both start and end
                    break  # Stop searching for ranges once a match is found
            else:
                thicknesses.append(0)  # Value not found in any range
        return thicknesses, startEnd, startEnd_origin , loc_origin
    
    
    def m1_filtering(self,line_list, loadedImage):
            r,c = loadedImage.shape
           
            list_centre = [] # keep location

            for i in range(0,len(line_list),2):
                start_line = line_list[i]
                end_line = line_list[i+1]+1 

                #pixel offset to excluded from detection
                offset = 8 

                if end_line < offset:
                    continue

                if start_line > r - offset:
                    continue

                adjust_start=start_line-5
                adjust_end=end_line+5

                cropStart = 0 if adjust_start <=0 else adjust_start
                cropEnd =  r if adjust_end >= r else adjust_end
                display = loadedImage[cropStart:cropEnd, :]

                set_Q_N = np.percentile(display, self.qn)                                 # threshold
                _, binary_image =  cv2.threshold(display,set_Q_N,255,cv2.THRESH_BINARY)
                binary_image = np.where(binary_image==255,0,1)
                
                retach_back_binary = loadedImage.copy()
                retach_back_binary[:]=0
                retach_back_binary[cropStart:cropEnd, :] = binary_image
                norm_retach_back_binary,_,_ = self.normalize(retach_back_binary)

                binarized_rows = norm_retach_back_binary[start_line:end_line, :]
                b_r, b_c = binarized_rows.shape

                binary_thresh = self.bt                                              # threshold
                binary_result =False
                for j in range(b_r):
                    if np.sum(binarized_rows[j,:]) > b_c*binary_thresh:
                        binary_result = True
                        break

                if binary_result == True:
                    centre = int((line_list[i]+line_list[i+1])/2)
                    list_centre.append(centre)

            return list_centre
    
# Line denoise
class lineDenoising:
    def __init__(self,denoise_model_path,line_det):
        self.img_ori = None
        self.img = None
        self.img_draw = None
        self.b = None
        self.cw = True
        
        self.toDraw = False        
        self.startEnd = None
        self.isDenoise= False
        # self.csvPath = csvPath
        
        self.th_filter2_full, self.th_filter2_half = 2,4

        self.loc = None
        self.denoise_y = []
    
        self.f1,self.f3,self.f5 = 30,9,26 
        self.f2,self.f4 = 95, 190
        self.dt1,self.dt2 = 40,50
        self.thresh_canny,self.thresh_yolo,self.crop_height = 0.9,0.2,20

        self.ld = line_det
        #self.ld.choose_flow(flow_choice)
        # self.model_denoise = tf.keras.models.load_model(denoise_model_path)
        self.model_denoise = denoise_model_path #load model handle by streamlit



    def removeLine(self,image,LineAxis):
        # 1. crop
        line_overlay = image.copy()
        up = int(LineAxis-self.crop_height)
        down = int(LineAxis+self.crop_height)
        isResize = False
        if up<0: 
            down = down+up
            up=0
            isResize = True

        if down>image.shape[0]:  
            up = up-(down-image.shape[0])
            down=image.shape[0]
            isResize = True

        line_overlay = line_overlay[:][up:down]
        h,w = line_overlay.shape
        if isResize: line_overlay = self.resize40(line_overlay,h,w)

        # 2. add dimension and normalize
        input_image = np.expand_dims(line_overlay, axis=0)
        input_image = input_image/255.0

        # 3. run prediction (denoising)
        output_image = self.model_denoise.predict([input_image,input_image], verbose=0)
        output_image = np.clip(output_image, 0, 1)
        output_image = output_image.squeeze()  # Remove batch and channel dimensions
        output_image = output_image*255.0
        output_image = np.clip(output_image, 0, 255)

        # 4. 2nd Round Denoising (if necessary)
        if self.isdouble(output_image):
            input_image2 = np.expand_dims(output_image, axis=0)
            input_image2 = input_image2/255.0
            output_image2 = self.model_denoise.predict([input_image2,input_image2], verbose=0)
            output_image2 = np.clip(output_image2, 0, 1)
            output_image2 = output_image2.squeeze()  # Remove batch and channel dimensions
            output_image2 = output_image2*255.0
            output_image = np.clip(output_image2, 0, 255)


        if isResize: output_image = self.resizeOri(output_image,h,w)

        # 5. insert back the ROI to the whole image
        image[:][up:down] = output_image

        return image 


    def filter_crossText(self):
        remove = []
        h,w = self.img_ori.shape
        _, b = cv2.threshold(self.img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        for y in self.loc:
            line_overlay = self.img_ori.copy()
            up = int(y-self.crop_height)
            down = int(y+self.crop_height)
            isResize = False
            if up<0: 
                down = down+up
                up=0
                isResize = True

            if down>h:  
                up = up-(down-h)
                down=h
                isResize = True

            line_overlay = line_overlay[:][up:down]

            isFull = True
            if y > h/2: 
                isFull = False
                roi = b[y-1:y+2,:int(w/2)]
            else: 
                roi = b[y-1:y+2,:]

            black_pixels_count = np.sum(roi == 0) # black

            black_percentage = (black_pixels_count / (w*3)) * 100
            if (isFull==True) and (black_percentage>self.th_filter2_full):
                self.img[:][up:down] = line_overlay
                remove.append(y)
            if (isFull==False) and (black_percentage>self.th_filter2_half):
                self.img[:][up:down] = line_overlay
                remove.append(y)

        return self.img, remove


    def isdouble(self,img1):
        centre = int(img1.shape[0]/2)
        condition1 = (int(np.mean(np.array(img1[centre,10:50])))<180)
        if condition1 : return True
        else: return False


    def resize40(self,img,h,w):

        new_w = int(w*(40/h))
        new_img = cv2.resize(img, (new_w, 40), interpolation = cv2.INTER_LINEAR)

        return new_img


    def resizeOri(self,img,h,w):

        new_img = cv2.resize(img, (w, h), interpolation = cv2.INTER_LINEAR)

        return new_img


    def predict(self,image,isPath=True):
        # 1. Load and detect
        if isPath:
            self.img_draw = cv2.imread(image, cv2.IMREAD_UNCHANGED)
            if len(self.img_draw.shape)==3:
                self.img = cv2.cvtColor(self.img_draw, cv2.COLOR_RGB2GRAY)
                self.img_ori = self.img.copy()
            else: self.img = self.img_ori = self.img_draw 
        else: 
            if len(image.shape)==3:
                self.img = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                self.img_ori = self.img.copy()
                self.img_draw = self.img.copy()
            else:
                self.img_ori = self.img_draw = self.img = image
        return self.denoiseFlow() 


    def denoiseFlow(self):
        # line detection
        # self.img_draw,self.loc,thicknesses,startEnd,startEnd_origin,loc_origin
        # _,self.loc,_,self.startEnd = self.ld.predict(self.img,isPath=False)
        _,self.loc,_,self.startEnd,startEnd_origin,loc_origin = self.ld.predict(self.img,isPath=False)
        if not self.loc: 
            print("Didn't denoise")
            return self.img_ori,self.isDenoise
        else:
            # 1. Line Denoising
            for num, LineAxis in enumerate(self.loc):  
                if num==0: self.b = self.removeLine(self.img,LineAxis)
                else: self.b = self.removeLine(self.b,LineAxis)

            # 5. Filter2: Determine the line is crossing text or not.
            self.b,remove_y = self.filter_crossText()
            self.denoise_y = [x for x in self.loc if x not in remove_y]

            if not self.denoise_y: 
                return self.img,self.isDenoise
                
            else: 
                self.isDenoise= True
                
                """for y in self.denoise_y:
                    for startEnd_local in self.startEnd:
                        if y in startEnd_local:
                            thickness = startEnd_local[1]-startEnd_local[0]+1"""
                            # denoised_y
                            # self.lineProfile.append([h-y,[h-startEnd_local[0],h-startEnd_local[1]],thickness])

            # 6. 2nd iteration (Repeat step3 to step6)
            self.img = self.b.copy()        
            _,self.loc,_,self.startEnd,startEnd_origin,loc_origin = self.ld.predict(self.img,isPath=False)


            if not self.loc: return self.img,self.isDenoise
            else:
                for num, LineAxis in enumerate(self.loc):  
                    if num==0: self.b = self.removeLine(self.img,LineAxis)
                    else: self.b = self.removeLine(self.b,LineAxis)
                self.b,remove_y2 = self.filter_crossText()
                self.denoise_y2 = [x for x in self.loc if x not in remove_y2]
                self.denoise_y.extend(self.denoise_y2)

                if not self.denoise_y: self.isDenoise= False
                else: 
                    self.isDenoise= True
                    """unique_y = [x for x in self.denoise_y2 if x not in self.denoise_y]
                    for y in unique_y:
                        for startEnd_local in self.startEnd:
                            if y in startEnd_local:
                                thickness = startEnd_local[1]-startEnd_local[0]+1"""
                                #self.lineProfile.append([h-y,[h-startEnd_local[0],h-startEnd_local[1]],thickness])
                    
            
            return self.b,self.isDenoise
        
        
# Notification

def get_conf(data, centres, value_counts):
    y = centres[0]
    thickness = data[data[1]==y][2].max()
    radius = int(thickness/2)
    rangeLoc = value_counts[(value_counts.index >= y-radius) & (value_counts.index <= y+radius)]
    conf = rangeLoc.sum()
    centres = [x for x in centres if y+radius <= x <= y-radius]
    return centres, y, conf

def notification(j_path,c_path):    
    json_path = j_path
    csv_path = c_path
    N = 100
    stepN = 10

    # 1. Get step confirmation counter and isNotify from bin file
    with open(json_path, 'r') as file:
        data = json.load(file)
    valueSC = data[0]["step_confirmation_counter"]
    isNotify = data[0]["isNotify"]  

    # Remove the notification data if more than 50
    if len(data)>51:
        first = [data[0]]
        last10 = data[-10: ]
        first.extend(last10)
        data = first

    # 2. get the line centre frequency and lineProfile confidence score
    dataALL = pd.read_csv(csv_path, header=None)
    dataN = dataALL.head(100)
    if len(dataN)==N:
        # check whether detected at same centre location centre by 20%
        value_counts = dataN[1].value_counts()
        filter20_value_count = value_counts[lambda x: x >= 20]
        centres = list(filter20_value_count.index)

        locID = []
        conf = []
        while True:
            if len(centres)>0:
                centres, y, score = get_conf(dataN, centres, value_counts)
                locID.append( y )
                conf.append(score)
            else:
                break


        #print(conf)
        # 3. add step confirmation counter
        if any(value >= 70 for value in conf):
            valueSC += 1 
        
        
        elif any(value >= 60 for value in conf): pass
        else:
            # reset SC counter
            valueSC = 0
            isNotify = False

        # 4. Check Notify Status
        if isNotify==False:
            if valueSC >= 5:
                # 5. Send Notify
                #print("Email has been sent to employee just now.")
                isNotify = True 
                current_datetime = datetime.now()
                new_notify = {
                    "current_datetime": current_datetime.isoformat(),
                    "step_confirmation_counter": valueSC,
                    "isNotify": isNotify
                }

                data.append(new_notify)

        # 6. Update information in bin file.
        data[0]["step_confirmation_counter"] = valueSC
        data[0]["isNotify"] = isNotify

        #print(data)

        try:
            with open(json_path, 'w') as file:
                json.dump(data, file)
            #print("Data successfully written to the JSON file.")
        except Exception as e:
            pass
            #print("Error occurred while writing data to the JSON file:", e)

        # 7. Update lineDetection metadata with N step.
        dataALL = dataALL.iloc[stepN: ]
        dataALL.reset_index(drop=True, inplace=True)
        dataALL.to_csv(csv_path, index=False)