#include <vector>
#include <iostream>
#include <cstdlib>
#include <cmath>

using namespace std;

class Neuron;

typedef vector<Neuron> Layer;

struct Connection{
	double weight;
	double Dweight;
};

class Neuron{
public:
	Neuron(unsigned numOutputs, unsigned index);
	void setOutputVal(double val){
		p_outputVal= val;
	}
	double getOutputVal(){
		return p_outputVal;
	}
	double getOutputGr(){
		return p_gradient;
	}
	void feedForward(Layer &prevLayer);
	void calOutputGrads(double targetVal);
	void calHiddenGrads(Layer &nextLayer);
	void updateOutputWeights(Layer &prevLayer);
private:
	static double eta;
	static double alpha;
	static double activate(double x);
	static double activateDeriv(double x);
	static double randomWeight(){return rand() / double(RAND_MAX) -0.5;}
	double sumDOW(Layer &nextLayer);
	double p_outputVal;
	vector<Connection> p_outputWeights;
	unsigned p_index;
	double p_gradient;
};

double Neuron::eta = 1.5;
double Neuron::alpha = 0.5;

void Neuron::updateOutputWeights(Layer &prevLayer){
	for(unsigned n=0; n<prevLayer.size(); ++n){
		
		Neuron &neuron = prevLayer[n];
		double oldDweight = neuron.p_outputWeights[p_index].Dweight;
		
		double newDweight = (eta * neuron.getOutputVal() * p_gradient) + (alpha * oldDweight) ;
		
		neuron.p_outputWeights[p_index].Dweight = newDweight;
		neuron.p_outputWeights[p_index].weight += newDweight;
		
	}
}

double Neuron::sumDOW(Layer &nextLayer){
	double sum=0.0;
	
	for(unsigned n=0; n<nextLayer.size()-1; ++n){
		sum += p_outputWeights[n].weight* nextLayer[n].p_gradient;
	}
	 
	return sum;
	
}

double Neuron::activate(double x){
	
	/*double actived;
	
	if(x>0){
		actived =x;	
	}
	if(x<=0){
		actived=0;
	}
	return actived; --- RELU  */
	
	return tanh(x);
}

double Neuron::activateDeriv(double x){
	/*double Dactived;
	if(x<0){
		Dactived = 0.0;
	}
	if(x>=0){
		Dactived = 1;
	}
	return Dactived;*/
	return 1.0 - x*x;
}

void Neuron::calHiddenGrads(Layer &nextLayer){
	double dow = sumDOW(nextLayer);
	p_gradient = dow * Neuron::activateDeriv(p_outputVal);
}

void Neuron::calOutputGrads(double targetVal){
	double delta = targetVal - p_outputVal;
	p_gradient = delta * Neuron::activateDeriv(p_outputVal);
}

void Neuron::feedForward(Layer &prevLayer){
	double sum = 0.0;
	
	for(unsigned n=0; n<prevLayer.size(); ++n){
		sum += prevLayer[n].p_outputVal * prevLayer[n].p_outputWeights[p_index].weight;
	}
	
	p_outputVal = Neuron::activate(sum);
	
}

Neuron::Neuron(unsigned numOutputs, unsigned index){
	
	for(unsigned c=0; c<numOutputs; ++c){
		p_outputWeights.push_back(Connection());
		p_outputWeights.back().weight = randomWeight();
	}
	
	p_index = index;
	
}

class Net
{
public:
	Net(vector<unsigned> topology);
	void feedForward(vector<double> &inputVals);
	void backProp(vector<double> &targetVals);
	void getResults(vector<double> &resultVals);
	double getAvgError(){
		return re;
	}
private:
	vector<Layer> p_layers;
	double p_error;
	double re;
	double ref;
};

void Net::getResults(vector<double> &resultVals){
	resultVals.clear();
	
	for(unsigned n=0; n< p_layers.back().size()-1; ++n ){
		resultVals.push_back(p_layers.back()[n].getOutputVal());
	}
	
}

void Net::backProp(vector<double> &targetVals){
	
	Layer &outputLayer = p_layers.back();
	
	p_error = 0.0;
	
	for(unsigned n=0; n< outputLayer.size()-1; ++n){
		double delta = targetVals[n]- outputLayer[n].getOutputVal();
		p_error += delta*delta;
	}
	
	p_error /= outputLayer.size() - 1;
	p_error += sqrt(p_error);
	
	
	re = (re * ref + p_error) / (ref + 1.0);
	
	for(unsigned n=0; n<outputLayer.size()-1; ++n){
		outputLayer[n].calOutputGrads(targetVals[n]);
	}
	
	for(unsigned layerNum=p_layers.size()-2; layerNum > 0; --layerNum){
		Layer &hiddenLayer = p_layers[layerNum];
		Layer &nextLayer = p_layers[layerNum+1];
		
		for(unsigned n=0; n<hiddenLayer.size(); ++n){
			hiddenLayer[n].calHiddenGrads(nextLayer);
		}
		
	}
	
	for(unsigned layerNum= p_layers.size() -1 ; layerNum>0; --layerNum){
		Layer &layer = p_layers[layerNum];
		Layer &prevLayer = p_layers[layerNum-1];
		
		for(unsigned n=0; n<layer.size()-1; ++n){
			layer[n].updateOutputWeights(prevLayer);
		}
		
	}
	
}

void Net::feedForward(vector<double> &inputVals){
	for(unsigned i=0; i < inputVals.size(); ++i){
		p_layers[0][i].setOutputVal(inputVals[i]);
	}
	for(unsigned layerNum=1; layerNum < p_layers.size(); ++layerNum){
		for(unsigned n=0; n< p_layers[layerNum].size()-1; ++n){
			Layer &prevLayer = p_layers[layerNum-1];
			p_layers[layerNum][n].feedForward(prevLayer);
		}
	}
	
}
//-----
unsigned layerNums=1;
//-------
Net::Net(vector<unsigned> topology){
	
	unsigned numLayers = topology.size();
	
	cout<<"\n\n ----------Starting Net Creation---------\n"<<endl;
	
	for(unsigned layerNum = 0; layerNum < numLayers; ++layerNum){
		
		p_layers.push_back(Layer());
		
		//------------------------------
		string lc = " (Hidden)";
		if(layerNum==0){
			lc=" (Input)";
		}
		if(layerNum==numLayers-1){
			lc=" (Output)";
		}
		cout<<"\n Created Layer_"<<layerNums<< lc <<endl;
		++layerNums;
		//--------------------------------
		unsigned numOutputs = layerNum == topology.size()-1 ? 0 : topology[layerNum+1];
		
		unsigned neuronNums=1;
		
		for(unsigned neuronNum=0; neuronNum <= topology[layerNum]; ++neuronNum){
			
			p_layers.back().push_back(Neuron(numOutputs, neuronNum));
			
			//------------------------------
			string nc = " (Hidden)";
			if(layerNum==0){
			nc=" (Input)";
			}
			if(layerNum==numLayers-1){
				nc=" (Output)";
			}
			if(neuronNum==topology[layerNum]){
				nc=" (Bias)";
			}
			cout<<"               Created Neuron_"<<neuronNums<<nc<<endl;
			++neuronNums;
			//--------------------------------
			
		}
		
		p_layers.back().back().setOutputVal(1.0);
		
	}
}

int main() {
	
	vector<unsigned> topology;
	topology.push_back(2);
	topology.push_back(2);
	topology.push_back(1);
	Net myNet(topology);
	
	cout<<"\n\n ---------------Net Created--------------\n\n"<<endl;
	
	unsigned number_of_tries = 0;
	cout<< " How many tries should the AI train to add 0 and 1? \n About 30 would be okay. \n So, How many?: ";
	cin>>number_of_tries;
	cout<<"\n";
	
	cout<<"\n ------------Starting Training-----------\n\n"<<endl;
	
	vector<double> inputVals;
	vector<double> resultVals;
	vector<double> targetVals;
	
	inputVals.push_back(0.0);
	inputVals.push_back(1.0);
	targetVals.push_back(1.0);
	

	
	int tr[] = {0,1,2};
	
	for(unsigned i=0; i<number_of_tries; ++i){
		
		if(i%3==0){
		
			inputVals[0] = 0.0;
			inputVals[1] = 0.0;
			targetVals[0] = 0.0;
		}if(i%3==1){
			inputVals[0] = 1.0;
			inputVals[1] = 0.0;
			targetVals[0] = 1.0;
		}else{
			inputVals[0] = 0.0;
			inputVals[1] = 1.0;
			targetVals[0] = 1.0;
		}
		
		
		myNet.feedForward(inputVals);
		myNet.backProp(targetVals);
		myNet.getResults(resultVals);
		
		cout<< " Try:" <<i+1<<endl;
		cout<< " Input-1: " << inputVals[0] << "    Input-2: " << inputVals[1] <<endl;
		cout<< " Target Value: " <<targetVals[0] <<endl;
		cout<< " Prediction: " << resultVals[0] <<endl;
		cout<< " Recent Average Error: " << myNet.getAvgError() <<"\n\n"<<endl;
		
		
		
	}
	
	cout<<"\n ------------Starting Testing-----------\n The AI learned to add 0 and 1 but will \n    also learn from your questions\n  -------------------------------------\n\n"<<endl;
	
	for(int i = 0; i<10; i++){
	
		cout<< " Input-1: ";
		cin>>inputVals[0];

		cout<< " Input-2: ";
		cin>>inputVals[1];

	
	cout<< " Result should be: ";
	cin>>targetVals[0];
	
	myNet.feedForward(inputVals);
	myNet.getResults(resultVals);
	
	if(resultVals[0]>=0.5){
		resultVals[0] = 1;
	}else{
		resultVals[0] = 0;
	}
	
	cout<< "\n Prediction: " << resultVals[0] <<endl;
	
	
	
	
	if(resultVals[0]==targetVals[0]){
		cout<< " Prediction TRUE \n";
	}else{
		cout<< " Prediction FALSE \n";
	}
	
	myNet.backProp(targetVals);
	cout<< " Learned from your question! Let's try again. \n\n" <<endl;

	}
	
	cout<< "\n\n ...Or rather not. I'm tired. Let me rest \n Press any key to exit...'" <<endl;
	
	return 0;
}
