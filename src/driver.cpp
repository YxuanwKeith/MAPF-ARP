#include <boost/program_options.hpp>
#include <boost/tokenizer.hpp>
#include <fstream>
#include <chrono>
#include <regex>
#include "LNS.h"
#include "AnytimeBCBS.h"
#include "AnytimeEECBS.h"
#include "PIBT/pibt.h"
#include "LNSW.h"
#include "CBS/CBS.h"
#include "SIPP.h"
#include "SpaceTimeAStar.h"

struct SummaryRow
{
    string solver;
    string map_file;
    string scenario_file;
    int agents = 0;
    int seed = 0;
    double runtime = 0;
    int sum_of_costs = 0;
    int initial_sum_of_costs = 0;
    int remaining_conflicts = 0;
    size_t iterations = 0;
    bool success = false;
    int final_delay = 0;
};

bool loadCanonicalPaths(const string& file_name, const Instance& instance,
                        int expected_agents, vector<Path>& paths, string& error)
{
    std::ifstream input(file_name);
    if (!input)
    {
        error = "cannot open " + file_name;
        return false;
    }

    paths.assign(expected_agents, {});
    vector<char> seen(expected_agents, false);
    const std::regex agent_pattern(R"(^\s*Agent\s+(\d+)\s*:)");
    const std::regex coordinate_pattern(R"(\((-?\d+)\s*,\s*(-?\d+)\))");
    string line;
    int line_number = 0;
    while (std::getline(input, line))
    {
        ++line_number;
        if (line.find_first_not_of(" \t\r") == string::npos)
            continue;
        std::smatch agent_match;
        if (!std::regex_search(line, agent_match, agent_pattern))
        {
            error = "line " + std::to_string(line_number) + " has no Agent prefix";
            return false;
        }
        int agent = std::stoi(agent_match[1].str());
        if (agent < 0 || agent >= expected_agents)
        {
            error = "line " + std::to_string(line_number) + " has out-of-range agent id";
            return false;
        }
        if (seen[agent])
        {
            error = "duplicate path for agent " + std::to_string(agent);
            return false;
        }

        for (auto it = std::sregex_iterator(line.begin(), line.end(), coordinate_pattern);
             it != std::sregex_iterator(); ++it)
        {
            int row = std::stoi((*it)[1].str());
            int col = std::stoi((*it)[2].str());
            if (row < 0 || row >= instance.num_of_rows ||
                col < 0 || col >= instance.num_of_cols)
            {
                error = "agent " + std::to_string(agent) + " has an out-of-range coordinate";
                return false;
            }
            int location = instance.linearizeCoordinate(row, col);
            if (instance.isObstacle(location))
            {
                error = "agent " + std::to_string(agent) + " visits an obstacle";
                return false;
            }
            if (!paths[agent].empty() &&
                !instance.validMove(paths[agent].back().location, location))
            {
                error = "agent " + std::to_string(agent) + " contains a non-adjacent move";
                return false;
            }
            paths[agent].emplace_back(location);
        }
        if (paths[agent].empty())
        {
            error = "agent " + std::to_string(agent) + " has an empty path";
            return false;
        }
        seen[agent] = true;
    }

    for (int agent = 0; agent < expected_agents; ++agent)
    {
        if (!seen[agent])
        {
            error = "missing path for agent " + std::to_string(agent);
            return false;
        }
    }
    return true;
}

void appendSummaryRow(const string& file_name, const SummaryRow& row)
{
    if (file_name.empty())
        return;
    std::ifstream infile(file_name);
    bool exist = infile.good();
    infile.close();
    std::ofstream out;
    if (exist)
        out.open(file_name, std::ios::app);
    else
    {
        out.open(file_name);
        out << "solver,map,scenario,agents,seed,runtime,sum_of_costs,initial_sum_of_costs,"
               "final_delay,remaining_conflicts,iterations,success" << std::endl;
    }
    out << row.solver << "," << row.map_file << "," << row.scenario_file << ","
        << row.agents << "," << row.seed << "," << row.runtime << ","
        << row.sum_of_costs << "," << row.initial_sum_of_costs << ","
        << row.final_delay << "," << row.remaining_conflicts << "," << row.iterations << ","
        << (row.success ? 1 : 0) << std::endl;
}


/* Main function */
int main(int argc, char** argv)
{
	namespace po = boost::program_options;
	// Declare the supported options.
	po::options_description desc("Allowed options");
	desc.add_options()
		("help", "produce help message")

		// params for the input instance and experiment settings
		("map,m", po::value<string>()->required(), "input file for map")
		("agents,a", po::value<string>()->required(), "input file for agents")
		("agentNum,k", po::value<int>()->default_value(0), "number of agents")
        ("output,o", po::value<string>(), "output file name (no extension)")
        ("outputPaths", po::value<string>(), "output file for paths")
        ("cutoffTime,t", po::value<double>()->default_value(7200), "cutoff time (seconds)")
		("screen,s", po::value<int>()->default_value(0),
		        "screen option (0: none; 1: LNS results; 2:LNS detailed results; 3: MAPF detailed results)")
        ("stats", po::value<string>(), "output stats file")

        // solver
        ("solver", po::value<string>()->default_value("LNS"), "solver (LNS, A-BCBS, A-EECBS)")
        ("sipp", po::value<bool>()->default_value(true), "Use SIPP as the single-agent solver")
		("seed", po::value<int>()->default_value(0), "Random seed")
        ("summary", po::value<string>(), "CSV file used to append unified solver results")
        ("initialPaths", po::value<string>(),
                "canonical external paths in Agent i:(row,col)->... format (LNS only)")
        ("initialLabel", po::value<string>()->default_value("Imported"),
                "label recorded for an imported initial solution")

        // params for LNSW
        ("penaltyBase", po::value<double>()->default_value(1.0), "LNSW base penalty for occupied resources")
        ("penaltyDelta", po::value<double>()->default_value(1.0), "LNSW penalty increment per conflict")
        ("weightIterations", po::value<int>()->default_value(-1), "LNSW iteration cap (-1 = unlimited)")
        ("goalPenaltyThreshold", po::value<double>()->default_value(10.0),
                "Goal penalty threshold before applying heuristic-based boosts")
        ("beamWidth", po::value<int>()->default_value(0),
                "Beam width for Weighted A* in LNSW (0 = disable)")
        ("penaltyPerturbation", po::value<int>()->default_value(0),
                "Number of stagnant iterations before halving penalties (<=0 disables)")
        ("lnswPostLNS", po::value<bool>()->default_value(true),
                "Continue with LNS-style replanning after LNSW finds a feasible solution")
        ("lnswFallback", po::value<bool>()->default_value(true),
                "Allow LNSW to stop early and hand the remaining time to LNS repair when no feasible solution is found")
        ("lnswFallbackRatio", po::value<double>()->default_value(0.95),
                "Fraction of time allocated to LNSW before fallback LNS (only if lnswFallback is true)")

        // params for LNS
        ("initLNS", po::value<bool>()->default_value(true),
             "use LNS to find initial solutions if the initial sovler fails")
        ("neighborSize", po::value<int>()->default_value(25), "Size of the neighborhood")
        ("uniformNeighbor", po::value<int>()->default_value(0),
                "Mode for sampling neighborhood sizes (0: fixed; 1: sample from {2,4,8,16,32}; 2: sample from [5,16])")
        ("maxIterations", po::value<int>()->default_value(-1), "maximum number of iterations (-1 = unlimited)")
        ("initAlgo", po::value<string>()->default_value("PP"),
                "MAPF algorithm for finding the initial solution (EECBS, PP, PPS, CBS, PIBT, winPIBT)")
        ("replanAlgo", po::value<string>()->default_value("PP"),
                "MAPF algorithm for replanning (EECBS, CBS, PP, PBS)")
        ("destoryStrategy", po::value<string>()->default_value("RandomWalkProb"),
                "Heuristics for finding subgroups (Random, RandomWalk, RandomWalkProb, Intersection, Adaptive)")
        ("tabuDiscount", po::value<double>()->default_value(1.0),
                "Discount factor applied to agents already in the tabu list (RandomWalkProb)")
        ("pibtWindow", po::value<int>()->default_value(5),
             "window size for winPIBT")
        ("winPibtSoftmode", po::value<bool>()->default_value(true),
             "winPIBT soft mode")

         // params for initLNS
        ("initDestoryStrategy", po::value<string>()->default_value("Adaptive"),
          "Heuristics for finding subgroups (Target, Collision, Random, Adaptive)")
        ("replanTime", po::value<double>(), "Cutoff time for a single replanning attempt (seconds)")
        ;
	po::variables_map vm;
	po::store(po::parse_command_line(argc, argv, desc), vm);

	if (vm.count("help")) {
		cout << desc << endl;
		return 1;
	}

    PIBTPPS_option pipp_option;
    pipp_option.windowSize = vm["pibtWindow"].as<int>();
    pipp_option.winPIBTSoft = vm["winPibtSoftmode"].as<bool>();

    po::notify(vm);

	srand((int)time(0));

    auto map_file = vm["map"].as<string>();
    auto scen_file = vm["agents"].as<string>();
	Instance instance(map_file, scen_file,
		vm["agentNum"].as<int>());
    double time_limit = vm["cutoffTime"].as<double>();
    int screen = vm["screen"].as<int>();
	srand(vm["seed"].as<int>());
    int summary_agents = vm["agentNum"].as<int>();
    if (summary_agents <= 0)
        summary_agents = instance.getDefaultNumberOfAgents();
    int summary_seed = vm["seed"].as<int>();

	if (vm["solver"].as<string>() == "LNS")
    {
        LNS lns(instance, time_limit,
                vm["initAlgo"].as<string>(),
                vm["replanAlgo"].as<string>(),
                vm["destoryStrategy"].as<string>(),
                vm["neighborSize"].as<int>(),
                vm["maxIterations"].as<int>(),
                vm["initLNS"].as<bool>(),
                vm["initDestoryStrategy"].as<string>(),
                vm["sipp"].as<bool>(),
                screen, pipp_option);
        if (vm.count("replanTime"))
            lns.setReplanTimeLimit(vm["replanTime"].as<double>());
        lns.setUniformNeighborMode(vm["uniformNeighbor"].as<int>());
        lns.setTabuDiscount(vm["tabuDiscount"].as<double>());
        bool succ = false;
        if (vm.count("initialPaths"))
        {
            vector<Path> initial_paths;
            string error;
            if (!loadCanonicalPaths(vm["initialPaths"].as<string>(), instance,
                                    summary_agents, initial_paths, error))
            {
                cerr << "Failed to load external initial paths: " << error << endl;
                return 2;
            }
            if (!lns.loadExternalSolution(initial_paths,
                                          vm["initialLabel"].as<string>(), true, false))
            {
                cerr << "External initial paths do not match the instance starts/goals." << endl;
                return 2;
            }
            succ = lns.runReplanOnly();
        }
        else
        {
            succ = lns.run();
        }
        if (succ)
        {
            lns.validateSolution();
            if (vm.count("outputPaths"))
                lns.writePathsToFile(vm["outputPaths"].as<string>());
        }
        if (vm.count("output"))
            lns.writeResultToFile(vm["output"].as<string>());
        if (vm.count("stats"))
            lns.writeIterStatsToFile(vm["stats"].as<string>());
        if (vm.count("summary"))
        {
            SummaryRow row;
            row.solver = lns.getSolverName();
            row.map_file = map_file;
            row.scenario_file = scen_file;
            row.agents = summary_agents;
            row.seed = summary_seed;
            row.runtime = lns.runtime;
            row.sum_of_costs = lns.sum_of_costs;
            row.initial_sum_of_costs = lns.getInitialSumOfCosts();
            row.final_delay = lns.getFinalDelay();
            row.remaining_conflicts = 0;
            row.iterations = lns.iteration_stats.size();
            row.success = succ;
            appendSummaryRow(vm["summary"].as<string>(), row);
        }
        // lns.writePathsToFile("path.txt");
    }
    else if (vm["solver"].as<string>() == "A-BCBS") // anytime BCBS(w, 1)
    {
        AnytimeBCBS bcbs(instance, time_limit, screen);
        bcbs.run();
        bcbs.validateSolution();
        if (vm.count("output"))
            bcbs.writeResultToFile(vm["output"].as<string>() + ".csv");
        if (vm.count("stats"))
            bcbs.writeIterStatsToFile(vm["stats"].as<string>());
    }
	else if (vm["solver"].as<string>() == "A-EECBS") // anytime EECBS
	{
        AnytimeEECBS eecbs(instance, time_limit, screen);
        eecbs.run();
        eecbs.validateSolution();
        if (vm.count("output"))
            eecbs.writeResultToFile(vm["output"].as<string>() + ".csv");
        if (vm.count("stats"))
            eecbs.writeIterStatsToFile(vm["stats"].as<string>());
    }
    else if (vm["solver"].as<string>() == "LNSW")
    {
        double base_penalty = vm["penaltyBase"].as<double>();
        double penalty_delta = vm["penaltyDelta"].as<double>();
        int max_iters = vm["weightIterations"].as<int>();
        double goal_penalty_threshold = vm["goalPenaltyThreshold"].as<double>();
        int beam_width = vm["beamWidth"].as<int>();
        int perturb_interval = vm["penaltyPerturbation"].as<int>();
        bool enable_post_lns = vm["lnswPostLNS"].as<bool>();
        bool enable_fallback = vm["lnswFallback"].as<bool>();
        double fallback_ratio = vm["lnswFallbackRatio"].as<double>();
        LNSW solver(instance, time_limit, vm["neighborSize"].as<int>(), screen,
                    base_penalty, penalty_delta, max_iters,
                    goal_penalty_threshold, beam_width, perturb_interval,
                    enable_post_lns, enable_fallback, fallback_ratio);
        LNSW::LNSConfig lns_cfg;
        lns_cfg.init_algo = vm["initAlgo"].as<string>();
        lns_cfg.replan_algo = vm["replanAlgo"].as<string>();
        lns_cfg.destroy_strategy = vm["destoryStrategy"].as<string>();
        lns_cfg.init_destroy_strategy = vm["initDestoryStrategy"].as<string>();
        lns_cfg.init_lns = vm["initLNS"].as<bool>();
        lns_cfg.use_sipp = vm["sipp"].as<bool>();
        lns_cfg.neighbor_size = vm["neighborSize"].as<int>();
        lns_cfg.max_iterations = vm["maxIterations"].as<int>();
        lns_cfg.uniform_neighbor = vm["uniformNeighbor"].as<int>();
        lns_cfg.tabu_discount = vm["tabuDiscount"].as<double>();
        lns_cfg.replan_time_limit = vm.count("replanTime") ? vm["replanTime"].as<double>() : -1;
        solver.setLNSConfig(lns_cfg);
        bool succ = solver.run();
        if (succ && screen > 1)
            solver.validateSolution();
        if (vm.count("output"))
            solver.writeResultToFile(vm["output"].as<string>());
        if (vm.count("stats"))
            solver.writeIterStatsToFile(vm["stats"].as<string>());
        if (succ && vm.count("outputPaths"))
        {
            solver.writePathsToFile(vm["outputPaths"].as<string>());
        }
        if (vm.count("summary"))
        {
            SummaryRow row;
            row.solver = solver.getSolverName();
            row.map_file = map_file;
            row.scenario_file = scen_file;
            row.agents = summary_agents;
            row.seed = summary_seed;
            row.runtime = solver.runtime;
            row.sum_of_costs = solver.sum_of_costs;
            row.initial_sum_of_costs = solver.getInitialSumOfCosts();
            row.final_delay = solver.getFinalDelay();
            row.remaining_conflicts = solver.getRemainingConflicts();
            row.iterations = solver.iteration_stats.size();
            row.success = succ;
            appendSummaryRow(vm["summary"].as<string>(), row);
        }
    }
    else if (vm["solver"].as<string>() == "CBS")
    {
        bool use_sipp = vm["sipp"].as<bool>();
        int total_agents = summary_agents;
        vector<SingleAgentSolver*> search_engines;
        search_engines.reserve(total_agents);
        for (int i = 0; i < total_agents; ++i)
        {
            if (use_sipp)
                search_engines.push_back(new SIPP(instance, i));
            else
                search_engines.push_back(new SpaceTimeAStar(instance, i));
        }
        PathTable path_table(instance.map_size);
        CBS cbs(search_engines, screen - 1, &path_table);
        cbs.setPrioritizeConflicts(true);
        cbs.setDisjointSplitting(false);
        cbs.setBypass(true);
        cbs.setRectangleReasoning(true);
        cbs.setCorridorReasoning(true);
        cbs.setHeuristicType(heuristics_type::WDG, heuristics_type::ZERO);
        cbs.setTargetReasoning(true);
        cbs.setMutexReasoning(false);
        cbs.setConflictSelectionRule(conflict_selection::EARLIEST);
        cbs.setNodeSelectionRule(node_selection::NODE_CONFLICTPAIRS);
        cbs.setSavingStats(false);
        cbs.setHighLevelSolver(high_level_solver_type::ASTAR, 1);
        auto start_cbs = std::chrono::high_resolution_clock::now();
        bool succ = cbs.solve(time_limit, 0);
        double cbs_runtime = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start_cbs).count();
        if (succ)
        {
            if (vm.count("outputPaths"))
                instance.savePaths(vm["outputPaths"].as<string>(), cbs.paths);
            instance.validateSolution(cbs.paths, cbs.solution_cost, 0);
            cout << "[CBS] solution cost = " << cbs.solution_cost << ", runtime = " << cbs_runtime << endl;
        }
        int sum_of_distances = 0;
        for (auto solver_ptr : search_engines)
        {
            sum_of_distances += solver_ptr->my_heuristic[solver_ptr->start_location];
            delete solver_ptr;
        }
        if (vm.count("summary"))
        {
            SummaryRow row;
            row.solver = "CBS";
            row.map_file = map_file;
            row.scenario_file = scen_file;
            row.agents = summary_agents;
            row.seed = summary_seed;
            row.runtime = cbs_runtime;
            row.sum_of_costs = succ ? cbs.solution_cost : -1;
            row.initial_sum_of_costs = row.sum_of_costs;
            row.final_delay = succ ? (cbs.solution_cost - sum_of_distances) : 0;
            row.remaining_conflicts = 0;
            row.iterations = 0;
            row.success = succ;
            appendSummaryRow(vm["summary"].as<string>(), row);
        }
    }
	else
    {
	    cerr << "Solver " << vm["solver"].as<string>() << " does not exist!" << endl;
	    exit(-1);
    }
	return 0;

}
