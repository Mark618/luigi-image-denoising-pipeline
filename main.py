#  Copyright (C) HT Consulting(Asia) Sdn Bhd
# All rights reserved.

# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
# Written by Mark Yean, mark.yean@htasia.com, 9/4/2024
# Version 0.1

from PIL import Image
import luigi
import os
import time
import luigi.mock
import utils
import cv2
import datetime
import csv
import psutil
import shutil
import logging
import init
import sqlite3

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer



# First stage move file from landing to Transform folder
class WatchDogMonitor(FileSystemEventHandler): 
    def __init__(self,source_folder,destination_folder,allow_ext):
       self.source_pth = source_folder
       self.destination_pth = destination_folder
       self.allow_ext = allow_ext
       
    def is_valid_image_pillow(self,file_name):
        try:
            with Image.open(file_name) as img:
                img.verify()
                return 0
        except (IOError, SyntaxError):
            return 1
       
    def on_created(self, event):
        if event and event.src_path.endswith(self.allow_ext):
            image_name = os.path.basename(event.src_path)
            check_img = self.is_valid_image_pillow(image_name)
            
            if check_img == 0:            
                shutil.move(os.path.join(self.source_pth,image_name),\
                    os.path.join(self.destination_pth,image_name)) 
            else:
                logging.info(f"{image_name} is not valid. Will not process")    
        
class StagingFlow_dog(luigi.Task): 
    # Move file from landing folder to Transform folder   
    destination_pth = luigi.Parameter()
    source_pth = luigi.Parameter()
    log_path = luigi.Parameter()
    format_time = luigi.Parameter()
    allowed_ext = ('.jpg','.tif','.tiff')
    
    
    def run(self):
        logging.info("Monitoring Landing Folder")
        event_handler = WatchDogMonitor(self.source_pth,self.destination_pth,self.allowed_ext)   
        obs = Observer()
        
        obs.schedule(event_handler,self.source_pth,recursive=False)
        obs.start()
        
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt as key_err:
            obs.stop()
        obs.join()
        
        with self.output().open("w") as outfile:
            outfile.write(" ")
                    
    def output(self):
        return luigi.mock.MockTarget(f"{self.log_path}{os.path.sep}{self.format_time}_L",is_tmp=True)
    


class NotificationTask(luigi.WrapperTask):
    
    source_pth = luigi.Parameter()
    format_time = luigi.Parameter()

    def requires(self):
        return NotifyCheckNumRecord(source_pth=self.source_pth,format_time = self.format_time)

    def run(self):              
        print("Analysis done completed.")

class NotifyCheckNumRecord(luigi.Task):
    source_pth = luigi.Parameter()
    format_time = luigi.Parameter()
    total_line = 0
    
    def run(self):  
        file_pth = f"{self.source_pth}{os.path.sep}{self.format_time}.csv"   
        with open(file_pth,'r') as file:
            li = file.readlines()
        self.total_line = len(li)-1
        print(f"Total line number {self.total_line}")
        with self.output().open("w") as outfile:
            outfile.write(" ")
        
    def output(self):        
        return luigi.mock.MockTarget(f"{self.source_pth}{os.path.sep}{self.format_time}_A") 
   
            
           
               
# First stage move file from landing to Transform folder
class LandCheckFile(luigi.Task): 
    source_pth = luigi.Parameter()
    log_path = luigi.Parameter()
    format_time = luigi.Parameter()
    min_files = luigi.IntParameter(default=1)
    
    
    allowed_ext = ('.jpg','.tif','.tiff')
    
    def run(self):       
        files = [f for f in os.listdir(self.source_pth) if f.endswith(self.allowed_ext)]
        
        while len(files) < self.min_files:                
            print(f"Waiting for at least {self.min_files} files. Found {len(files)} currently.")                
            time.sleep(5)
            files = [f for f in os.listdir(self.source_pth) if f.endswith(self.allowed_ext)]
        
        with self.output().open("w") as outfile:
            outfile.write(" ")    

    def output(self):
        return luigi.mock.MockTarget(f"{self.log_path}{os.path.sep}{self.format_time}_L",is_tmp=True)
    
    
class StagingFlow(luigi.WrapperTask): 
    # Move file from landing folder to Transform folder   
    destination_pth = luigi.Parameter()
    source_pth = luigi.Parameter()
    log_path = luigi.Parameter()
    format_time = luigi.Parameter()
    allowed_ext = ('.jpg','.tif','.tiff')
    
    def requires(self):
        return [LandCheckFile(log_path=self.log_path,source_pth=self.source_pth,format_time=self.format_time)] 
    
    def run(self):
        # Only move image file in case other type of file in the folder
        files = [f for f in os.listdir(self.source_pth) if f.endswith(self.allowed_ext)]
        for filename in files:
            shutil.move(os.path.join(self.source_pth,filename),os.path.join(self.destination_pth,filename))  
 
 
# Perform line detection on Transform folder       
class LineDetectionTask(luigi.WrapperTask):
    source_pth = luigi.Parameter()
    output_pth = luigi.Parameter()
    complete_pth = luigi.Parameter()
    
    line_det_obj = utils.lineDetection('m1')
    allowed_ext = ('.jpg','.tif','.tiff')
    format_time = datetime.datetime.now().strftime("%Y%m%d")
    
    def requires(self):
        return CheckFilesTask(source_pth=self.source_pth)
    
    def move_complete(self):
        files = [f for f in os.listdir(self.source_pth) if f.endswith(self.allowed_ext)]
        for filename in files:
            shutil.move(os.path.join(self.source_pth,filename),os.path.join(self.complete_pth,filename)) 
    
    def run(self):
        files = sorted([f for f in os.listdir(self.source_pth) if f.endswith(self.allowed_ext)] )
        
        result_pth =f"{self.output_pth}{os.path.sep}{self.format_time}.csv"
        
        if os.path.exists(result_pth):
            with open(result_pth,'a') as outfile:
                writer = csv.writer(outfile)                               
                for filename in files: 
                    img_path = os.path.join(self.source_pth,filename)
                    img_read = cv2.imread(img_path,cv2.IMREAD_UNCHANGED)
                    _, _, thickness,_,startEnd_origin,loc_origin = self.line_det_obj.predict(img_read)
                    
                    description = {
                            'loc_origin': loc_origin,
                            'thicknesses': thickness,
                            'startEnd_origin':startEnd_origin
                        }
                    ID_num = 12
                    current_time = datetime.datetime.now()
                    base_fn = os.path.basename(filename)
                    writer.writerow([ID_num,base_fn,current_time,2,description])
        else:
            with open(result_pth,'a') as outfile:
                writer = csv.writer(outfile)
                writer.writerow( ['ID', 'Filename', 'DateTime','Anomaly_ID','Description'])
                
                for filename in files: 
                    img_path = os.path.join(self.source_pth,filename)
                    img_read = cv2.imread(img_path,cv2.IMREAD_UNCHANGED)
                    _, _, thickness,_,startEnd_origin,loc_origin = self.line_det_obj.predict(img_read)
                    
                    description = {
                            'loc_origin': loc_origin,
                            'thicknesses': thickness,
                            'startEnd_origin':startEnd_origin
                        }
                    ID_num = 12
                    current_time = datetime.datetime.now()
                    base_fn = os.path.basename(filename)
                    writer.writerow([ID_num,base_fn,current_time,2,description])
        
        self.move_complete()    
 
class CheckFilesTask(luigi.Task):
    #Check Number of file in Folder
    source_pth = luigi.Parameter()
    min_files = luigi.IntParameter(default=1)

    allowed_ext = ('.jpg','.tif','.tiff')
    
    def run(self):
        files = [f for f in os.listdir(self.source_pth) if f.endswith(self.allowed_ext)]
        
        while len(files) < self.min_files:                
            print(f"Waiting for at least {self.min_files} files. Found {len(files)} currently.")                
            time.sleep(5)
            files = [f for f in os.listdir(self.source_pth) if f.endswith(self.allowed_ext)]
            
        with self.output().open("w") as outfile:
            outfile.write("")    

    def output(self):
        return luigi.mock.MockTarget(f"_L.txt",is_tmp=True) 

            
                 
if __name__ == "__main__":
    
    # Main program
    # Get current time
    now = datetime.datetime.now().strftime("%Y%m%d")   
    format_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Get current working directory
    current_path = os.getcwd() 
    pipe_type = os.path.sep  
    
    # Initialize folder and others
    setup_prgm = init.InitProgram()
    setup_prgm.init()   
   
    
    
    # Read config file
    config_pth = setup_prgm.cfg_file_name
    config = luigi.configuration.get_config()
    config.read(config_pth)  
    logging.basicConfig(filename=f"{setup_prgm.current_date_log}{pipe_type}log.txt", format='%(asctime)s - %(message)s')
    
    # Set up folder that are going to be used
    # If folder exist will not create
    logging.info("All required folder created.")   
    source_pth = setup_prgm.source_pth
    destination_pth = setup_prgm.destination_pth
    complete_pth = setup_prgm.complete_pth
    
    transform_pth = destination_pth
    
    output_pth = setup_prgm.output_pth
    model_path = f"{current_path}{pipe_type}model"    
    log_path = setup_prgm.log_path
    
    
    # Set the current date directory
    current_date_log = setup_prgm.current_date_log 
    current_complete = setup_prgm.current_complete  
    
    
    setup_prgm.db_init()
    logging.info("Database setup complete.")
    
    # Get the current process id
    pid = os.getpid()
    p = psutil.Process(pid)
    # Set number of cpu
    num_cpu = psutil.cpu_count()
    num_cpu_use = [i for i in range(4)]
    p.cpu_affinity(num_cpu_use)
    
    
    
    # luigi.build([LineDetectionTask(source_pth=transform_pth,output_pth = line_det_pth,complete_pth=current_complete),StagingFlow(destination_pth=destination_pth,log_path=current_date_log,source_pth=source_pth,format_time=format_time)], workers=2,local_scheduler=True)
    
    luigi.build([StagingFlow(destination_pth=destination_pth,log_path=current_date_log,source_pth=source_pth,format_time=format_time)], workers=1,local_scheduler=True)
    
